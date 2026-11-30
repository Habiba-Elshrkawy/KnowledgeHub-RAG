import re
import string
from collections import Counter
from pathlib import Path

import pandas as pd
import pyodbc
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

import rag_graph
from rag_graph import ask_graph, LLM_MODEL, EMBED_MODEL, TOP_K


# =====================================
# 1. Settings
# =====================================

RUN_NAME = "LangGraph RAG - analyze/grade/retry"
SAMPLE_SIZE = 150
SEED = 42
LIMIT_QUESTIONS = 20     # ابدئي بـ 20، وبعدين خليها 150

RESULTS_FILE = Path("data") / "rag_eval_langgraph.csv"
BASIC_FILE = Path("data") / "rag_eval_basic.csv"


# =====================================
# 2. SQL Server + same sample as Basic RAG
# =====================================

driver = [d for d in pyodbc.drivers() if "SQL Server" in d][-1]

engine = create_engine(
    URL.create(
        "mssql+pyodbc",
        host=".",
        database="KnowledgeHubDB",
        query={
            "driver": driver,
            "trusted_connection": "yes",
            "TrustServerCertificate": "yes",
        },
    ),
    fast_executemany=False,
)

questions_df = pd.read_sql(
    "SELECT source_question_id, question, expected_answer FROM EvaluationQuestions",
    engine,
)
questions_df = questions_df[questions_df["expected_answer"].fillna("").str.strip() != ""]
sample_df = questions_df.sample(n=SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)
target_df = sample_df.head(LIMIT_QUESTIONS)


# =====================================
# 3. Metrics
# =====================================

def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def exact_match(pred, gold):
    return int(normalize(pred) == normalize(gold))

def f1_score(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    overlap = sum((Counter(p) & Counter(g)).values())
    if not p or not g or overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


# =====================================
# 4. Resume
# =====================================

done_ids = set()
if RESULTS_FILE.exists():
    done_ids = set(
        pd.read_csv(RESULTS_FILE, dtype=str, keep_default_na=False)["source_question_id"]
    )

todo_df = target_df[~target_df["source_question_id"].isin(done_ids)]
print("Already answered:", len(done_ids), "| Remaining now:", len(todo_df))


# =====================================
# 5. Run the graph
# =====================================

write_header = not RESULTS_FILE.exists()

for n, row in enumerate(todo_df.itertuples(index=False), start=1):
    try:
        result = ask_graph(row.question)
    except Exception as e:
        print(f"\nStopped: {e}")
        print("Progress is saved. Run again later to continue.")
        break

    gold = row.expected_answer
    prediction = result["answer"]
    in_context = any(normalize(gold) in normalize(c["text"]) for c in result["contexts"])

    record = {
        "source_question_id": row.source_question_id,
        "question": row.question,
        "expected": gold,
        "prediction": prediction,
        "em": exact_match(prediction, gold),
        "f1": round(f1_score(prediction, gold), 4),
        "answer_in_context": int(in_context),
        "abstained": int(normalize(prediction) == "i dont know"),
        "retries": result["retries"],
        "graded_relevant": int(result["relevant"]),
    }

    pd.DataFrame([record]).to_csv(
        RESULTS_FILE, mode="a", header=write_header, index=False, encoding="utf-8-sig"
    )
    write_header = False

    if n % 10 == 0:
        print(f"Answered {len(done_ids) + n}")

rag_graph.qdrant.close()


# =====================================
# 6. Report + fair comparison with Basic RAG
# =====================================

if not RESULTS_FILE.exists():
    raise SystemExit("No results yet.")

graph_res = pd.read_csv(RESULTS_FILE, encoding="utf-8-sig", dtype={"source_question_id": str})
graph_res = graph_res[graph_res["source_question_id"].isin(target_df["source_question_id"])]

cols = ["em", "f1", "answer_in_context", "abstained"]
table = {"LangGraph": graph_res[cols].mean()}

if BASIC_FILE.exists():
    basic = pd.read_csv(BASIC_FILE, encoding="utf-8-sig", dtype={"source_question_id": str})
    basic = basic[basic["source_question_id"].isin(graph_res["source_question_id"])]
    table["Basic RAG"] = basic[cols].mean()

print(f"\n===== Results on {len(graph_res)} questions =====")
print(pd.DataFrame(table).round(4).T.to_string())
print("\nAvg retries per question :", round(graph_res["retries"].mean(), 3))
print("Questions that retried   :", int((graph_res["retries"] > 0).sum()))


# =====================================
# 7. Save to SQL Server (only when all 150 are done)
# =====================================

if len(graph_res) == SAMPLE_SIZE:
    with engine.begin() as connection:
        exists = connection.execute(
            text("SELECT COUNT(*) FROM RagEvaluationRuns WHERE run_name = :n"),
            {"n": RUN_NAME},
        ).scalar()

        if exists == 0:
            connection.execute(
                text("""
                    INSERT INTO RagEvaluationRuns
                        (run_name, llm_model, embed_model, top_k, total_questions,
                         exact_match, f1, answer_in_context, abstain_rate)
                    VALUES
                        (:run_name, :llm_model, :embed_model, :top_k, :total,
                         :em, :f1, :in_ctx, :abstain)
                """),
                {
                    "run_name": RUN_NAME, "llm_model": LLM_MODEL,
                    "embed_model": EMBED_MODEL, "top_k": TOP_K,
                    "total": len(graph_res),
                    "em": float(graph_res["em"].mean()),
                    "f1": float(graph_res["f1"].mean()),
                    "in_ctx": float(graph_res["answer_in_context"].mean()),
                    "abstain": float(graph_res["abstained"].mean()),
                },
            )
            print("Run saved to RagEvaluationRuns.")
else:
    print(f"\nPartial run ({len(graph_res)}/{SAMPLE_SIZE}): not saved to SQL Server yet.")

engine.dispose()