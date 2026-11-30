import numpy as np
import pandas as pd
import pyodbc
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# =====================================
# 1. Settings
# =====================================

RUN_NAME = "Baseline - Dense Search"
COLLECTION_NAME = "knowledge_hub"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
TOP_K = 5
ENCODE_BATCH = 64
LIMIT_QUESTIONS = None     # مثلاً 500 لتجربة سريعة، None للكل

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# =====================================
# 2. Connect to SQL Server
# =====================================

driver = [d for d in pyodbc.drivers() if "SQL Server" in d][-1]

connection_url = URL.create(
    "mssql+pyodbc",
    host=".",
    database="KnowledgeHubDB",
    query={
        "driver": driver,
        "trusted_connection": "yes",
        "TrustServerCertificate": "yes",
    },
)

engine = create_engine(connection_url, fast_executemany=False)


# =====================================
# 3. Create EvaluationRuns table (if missing)
# =====================================

with engine.begin() as connection:
    connection.execute(text("""
        IF OBJECT_ID('dbo.EvaluationRuns', 'U') IS NULL
        CREATE TABLE dbo.EvaluationRuns (
            run_id INT IDENTITY(1,1) PRIMARY KEY,
            run_name NVARCHAR(200) NOT NULL,
            model_name NVARCHAR(200) NULL,
            top_k INT NOT NULL,
            total_questions INT NOT NULL,
            hit_rate FLOAT NOT NULL,
            answer_hit_rate FLOAT NOT NULL,
            mrr FLOAT NOT NULL,
            created_at DATETIME2 NOT NULL DEFAULT SYSDATETIME()
        )
    """))


# =====================================
# 4. Load Evaluation Questions
# =====================================

questions_df = pd.read_sql(
    "SELECT document_id, question, expected_answer FROM EvaluationQuestions",
    engine,
)

if LIMIT_QUESTIONS:
    questions_df = questions_df.head(LIMIT_QUESTIONS)

print("Questions to evaluate:", len(questions_df))


# =====================================
# 5. Load Model and Qdrant
# =====================================

model = SentenceTransformer(MODEL_NAME)
client = QdrantClient(path="qdrant_local")


# =====================================
# 6. Evaluate
# =====================================

hits = []
answer_hits = []
reciprocal_ranks = []

questions = questions_df["question"].tolist()
doc_ids = questions_df["document_id"].tolist()
answers = questions_df["expected_answer"].fillna("").tolist()

for start in range(0, len(questions), ENCODE_BATCH):
    q_batch = questions[start:start + ENCODE_BATCH]
    vectors = model.encode(
        [QUERY_PREFIX + q for q in q_batch],
        normalize_embeddings=True,
    )

    for i, vector in enumerate(vectors):
        idx = start + i
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector.tolist(),
            limit=TOP_K,
        ).points

        retrieved_docs = [r.payload["document_id"] for r in results]
        correct_doc = int(doc_ids[idx])

        # Hit + Reciprocal Rank
        if correct_doc in retrieved_docs:
            rank = retrieved_docs.index(correct_doc) + 1
            hits.append(1)
            reciprocal_ranks.append(1 / rank)
        else:
            hits.append(0)
            reciprocal_ranks.append(0.0)

        # Answer Hit: الإجابة موجودة فعلاً في نص أي chunk
        answer = answers[idx].strip().lower()
        found = bool(answer) and any(
            answer in r.payload["text"].lower() for r in results
        )
        answer_hits.append(1 if found else 0)

    done = min(start + ENCODE_BATCH, len(questions))
    if done % 640 == 0 or done == len(questions):
        print(f"Evaluated {done}/{len(questions)}")


# =====================================
# 7. Results
# =====================================

hit_rate = float(np.mean(hits))
answer_hit_rate = float(np.mean(answer_hits))
mrr = float(np.mean(reciprocal_ranks))

print("\n===== Results =====")
print(f"Hit Rate@{TOP_K}        : {hit_rate:.4f}")
print(f"Answer Hit Rate@{TOP_K} : {answer_hit_rate:.4f}")
print(f"MRR                : {mrr:.4f}")


# =====================================
# 8. Save Run in SQL Server
# =====================================

with engine.begin() as connection:
    connection.execute(
        text("""
            INSERT INTO EvaluationRuns
                (run_name, model_name, top_k, total_questions,
                 hit_rate, answer_hit_rate, mrr)
            VALUES
                (:run_name, :model_name, :top_k, :total_questions,
                 :hit_rate, :answer_hit_rate, :mrr)
        """),
        {
            "run_name": RUN_NAME,
            "model_name": MODEL_NAME,
            "top_k": TOP_K,
            "total_questions": len(questions),
            "hit_rate": hit_rate,
            "answer_hit_rate": answer_hit_rate,
            "mrr": mrr,
        },
    )

print("Run saved to EvaluationRuns.")

client.close()
engine.dispose()