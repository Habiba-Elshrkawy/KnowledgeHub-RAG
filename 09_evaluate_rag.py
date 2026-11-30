import os
import re
import string
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import pyodbc
from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# =====================================
# 1. Settings
# =====================================

load_dotenv(Path(__file__).parent / ".env")

RUN_NAME = "Basic RAG - Dense + Groq"
COLLECTION_NAME = "knowledge_hub"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "qwen/qwen3.8-27b"     # نفس الموديل اللي في 08
TOP_K = 5
SAMPLE_SIZE = 150
SEED = 42
MAX_RETRIES = 3

RESULTS_FILE = Path("data") / "rag_eval_basic.csv"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

SYSTEM_PROMPT = (
    "You are a question answering assistant. "
    "Answer ONLY using the provided context. "
    "If the context does not contain the answer, reply exactly: I don't know. "
    "Keep the answer short (a few words or one sentence). "
    "Do not use outside knowledge."
)


# =====================================
# 2. SQL Server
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

with engine.begin() as connection:
    connection.execute(text("""
        IF OBJECT_ID('dbo.RagEvaluationRuns', 'U') IS NULL
        CREATE TABLE dbo.RagEvaluationRuns (
            run_id INT IDENTITY(1,1) PRIMARY KEY,
            run_name NVARCHAR(200) NOT NULL,
            llm_model NVARCHAR(200) NULL,
            embed_model NVARCHAR(200) NULL,
            top_k INT NOT NULL,
            total_questions INT NOT NULL,
            exact_match FLOAT NOT NULL,
            f1 FLOAT NOT NULL,
            answer_in_context FLOAT NOT NULL,
            abstain_rate FLOAT NOT NULL,
            created_at DATETIME2 NOT NULL DEFAULT SYSDATETIME()
        )
    """))

questions_df = pd.read_sql(
    "SELECT source_question_id, question, expected_answer FROM EvaluationQuestions",
    engine,
)
questions_df = questions_df[questions_df["expected_answer"].fillna("").str.strip() != ""]
sample_df = questions_df.sample(n=SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)

print("Questions in sample:", len(sample_df))


# =====================================
# 3. Metrics (SQuAD style)
# =====================================

def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def exact_match(pred: str, gold: str) -> int:
    return int(normalize(pred) == normalize(gold))

def f1_score(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    overlap = sum(common.values())
    if not p or not g or overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


# =====================================
# 4. Resume: skip questions already answered
# =====================================

done_rows = []
if RESULTS_FILE.exists():
    done_rows = pd.read_csv(RESULTS_FILE, dtype=str, keep_default_na=False).to_dict("records")

done_ids = {r["source_question_id"] for r in done_rows}
todo_df = sample_df[~sample_df["source_question_id"].isin(done_ids)]

print("Already answered:", len(done_ids))
print("Remaining       :", len(todo_df))


# =====================================
# 5. Run RAG on remaining questions
# =====================================

if len(todo_df) > 0:
    embedder = SentenceTransformer(EMBED_MODEL)
    qdrant = QdrantClient(path="qdrant_local")
    llm = Groq(api_key=os.environ["GROQ_API_KEY"])

    def retrieve(question):
        vector = embedder.encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()
        points = qdrant.query_points(
            collection_name=COLLECTION_NAME, query=vector, limit=TOP_K
        ).points
        return [p.payload for p in points]

    def build_prompt(question, contexts):
        ctx = "\n\n".join(f"[{i+1}] ({c['title']}) {c['text']}" for i, c in enumerate(contexts))
        return f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"

    def generate(user_prompt):
        for attempt in range(MAX_RETRIES):
            try:
                r = llm.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0,
                    max_tokens=1024,
                )
                out = r.choices[0].message.content or ""
                out = re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL)
                return out.strip()
            except Exception as e:
                wait = 10 * (attempt + 1)
                print(f"  LLM error ({type(e).__name__}); retry in {wait}s")
                time.sleep(wait)
        return None   # فشل نهائي

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    write_header = not RESULTS_FILE.exists()

    for n, row in enumerate(todo_df.itertuples(index=False), start=1):
        contexts = retrieve(row.question)
        prediction = generate(build_prompt(row.question, contexts))

        if prediction is None:
            print("\nStopped (LLM unavailable or quota reached).")
            print("Progress is saved. Run the script again later to continue.")
            break

        gold = row.expected_answer
        in_context = any(normalize(gold) in normalize(c["text"]) for c in contexts)

        record = {
            "source_question_id": row.source_question_id,
            "question": row.question,
            "expected": gold,
            "prediction": prediction,
            "em": exact_match(prediction, gold),
            "f1": round(f1_score(prediction, gold), 4),
            "answer_in_context": int(in_context),
            "abstained": int(normalize(prediction) == "i dont know"),
        }

        pd.DataFrame([record]).to_csv(
            RESULTS_FILE, mode="a", header=write_header,
            index=False, encoding="utf-8-sig",
        )
        write_header = False

        if n % 10 == 0:
            print(f"Answered {len(done_ids) + n}/{len(sample_df)}")

    qdrant.close()


# =====================================
# 6. Final metrics
# =====================================

results = pd.read_csv(RESULTS_FILE, encoding="utf-8-sig")

if len(results) < len(sample_df):
    print(f"\nIncomplete: {len(results)}/{len(sample_df)}. Run again to finish.")
else:
    em = results["em"].mean()
    f1 = results["f1"].mean()
    in_ctx = results["answer_in_context"].mean()
    abstain = results["abstained"].mean()

    print("\n===== Results =====")
    print(f"Questions          : {len(results)}")
    print(f"Exact Match        : {em:.4f}")
    print(f"F1                 : {f1:.4f}")
    print(f"Answer in context  : {in_ctx:.4f}")
    print(f"Abstain (I don't know): {abstain:.4f}")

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
                    "total": len(results), "em": float(em), "f1": float(f1),
                    "in_ctx": float(in_ctx), "abstain": float(abstain),
                },
            )
            print("Run saved to RagEvaluationRuns.")
        else:
            print("Run already saved before; skipping insert.")

engine.dispose()