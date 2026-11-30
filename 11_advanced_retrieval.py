import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyodbc
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# =====================================
# 1. Settings
# =====================================

COLLECTION_NAME = "knowledge_hub"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

TOP_K = 5
CANDIDATES = 20        # عدد المرشحين قبل الدمج / الـ rerank
RRF_K = 60
SAMPLE_SIZE = 100     # عينة عشان الـ reranker على CPU
SEED = 42
MIN_CHUNK_LENGTH = 30


# =====================================
# 2. Load chunks (نفس فلتر 06 عشان تتطابق مع Qdrant)
# =====================================

chunks = []
with open(Path("data") / "chunks.jsonl", encoding="utf-8") as f:
    for line in f:
        c = json.loads(line)
        if len(c["text"]) >= MIN_CHUNK_LENGTH:
            chunks.append(c)

chunk_ids = [c["chunk_id"] for c in chunks]
by_id = {c["chunk_id"]: c for c in chunks}
print("Chunks loaded:", len(chunks))


# =====================================
# 3. BM25 index (في الذاكرة)
# =====================================

def tokenize(s: str):
    return re.findall(r"\w+", s.lower())

print("Building BM25 index...")
bm25 = BM25Okapi([tokenize(f"{c['title']} {c['text']}") for c in chunks])


# =====================================
# 4. Models + Qdrant
# =====================================

embedder = SentenceTransformer(EMBED_MODEL)
reranker = CrossEncoder(RERANK_MODEL)
client = QdrantClient(path="qdrant_local")


# =====================================
# 5. Questions (نفس العينة في كل التجارب)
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
    "SELECT document_id, question, expected_answer FROM EvaluationQuestions",
    engine,
)
questions_df = questions_df[questions_df["expected_answer"].fillna("").str.strip() != ""]
sample_df = questions_df.sample(n=SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)

questions = sample_df["question"].tolist()
doc_ids = sample_df["document_id"].astype(int).tolist()
answers = sample_df["expected_answer"].tolist()

print("Questions in sample:", len(questions))

query_vectors = embedder.encode(
    [QUERY_PREFIX + q for q in questions],
    batch_size=64,
    normalize_embeddings=True,
)


# =====================================
# 6. Retrieval methods
# =====================================

def dense_search(vector, k):
    points = client.query_points(
        collection_name=COLLECTION_NAME, query=vector.tolist(), limit=k
    ).points
    return [p.payload["chunk_id"] for p in points]


def bm25_search(question, k):
    scores = bm25.get_scores(tokenize(question))
    top = np.argsort(scores)[::-1][:k]
    return [chunk_ids[j] for j in top]


def rrf_fuse(rankings, k=RRF_K):
    scores = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def rerank(question, candidate_ids):
    pairs = [
        (question, f"{by_id[c]['title']}: {by_id[c]['text']}")
        for c in candidate_ids
    ]
    scores = reranker.predict(pairs)
    order = np.argsort(scores)[::-1]
    return [candidate_ids[j] for j in order]


# =====================================
# 7. Metrics
# =====================================

def score(top_ids, correct_doc, answer):
    docs = [by_id[c]["document_id"] for c in top_ids]
    if correct_doc in docs:
        hit, rr = 1, 1.0 / (docs.index(correct_doc) + 1)
    else:
        hit, rr = 0, 0.0

    ans = answer.strip().lower()
    ans_hit = int(bool(ans) and any(ans in by_id[c]["text"].lower() for c in top_ids))
    return hit, ans_hit, rr


METHODS = ["Dense", "BM25", "Hybrid (RRF)", "Hybrid + Rerank"]
metrics = {m: {"hit": [], "ans": [], "rr": []} for m in METHODS}


# =====================================
# 8. Evaluate
# =====================================

for i, question in enumerate(questions):
    dense_ids = dense_search(query_vectors[i], CANDIDATES)
    bm25_ids = bm25_search(question, CANDIDATES)
    hybrid_ids = rrf_fuse([dense_ids, bm25_ids])[:CANDIDATES]
    reranked_ids = rerank(question, hybrid_ids)

    results = {
        "Dense": dense_ids[:TOP_K],
        "BM25": bm25_ids[:TOP_K],
        "Hybrid (RRF)": hybrid_ids[:TOP_K],
        "Hybrid + Rerank": reranked_ids[:TOP_K],
    }

    for method, top_ids in results.items():
        hit, ans_hit, rr = score(top_ids, doc_ids[i], answers[i])
        metrics[method]["hit"].append(hit)
        metrics[method]["ans"].append(ans_hit)
        metrics[method]["rr"].append(rr)

    if (i + 1) % 100 == 0:
        print(f"Evaluated {i + 1}/{len(questions)}")


# =====================================
# 9. Report
# =====================================

summary = pd.DataFrame({
    m: {
        f"Hit@{TOP_K}": np.mean(v["hit"]),
        f"AnswerHit@{TOP_K}": np.mean(v["ans"]),
        "MRR": np.mean(v["rr"]),
    }
    for m, v in metrics.items()
}).T

print(f"\n===== Results on {len(questions)} questions =====")
print(summary.round(4).to_string())


# =====================================
# 10. Save to SQL Server
# =====================================

with engine.begin() as connection:
    for method, row in summary.iterrows():
        run_name = f"[{SAMPLE_SIZE}q] {method}"
        exists = connection.execute(
            text("SELECT COUNT(*) FROM EvaluationRuns WHERE run_name = :n"),
            {"n": run_name},
        ).scalar()
        if exists:
            continue

        model_desc = EMBED_MODEL
        if "Rerank" in method:
            model_desc += " + " + RERANK_MODEL

        connection.execute(
            text("""
                INSERT INTO EvaluationRuns
                    (run_name, model_name, top_k, total_questions,
                     hit_rate, answer_hit_rate, mrr)
                VALUES
                    (:run_name, :model_name, :top_k, :total,
                     :hit, :ans, :mrr)
            """),
            {
                "run_name": run_name,
                "model_name": model_desc,
                "top_k": TOP_K,
                "total": len(questions),
                "hit": float(row[f"Hit@{TOP_K}"]),
                "ans": float(row[f"AnswerHit@{TOP_K}"]),
                "mrr": float(row["MRR"]),
            },
        )
print("Runs saved to EvaluationRuns.")


# =====================================
# 11. Metadata filtering demo (مش جزء من التقييم)
# =====================================

demo_question = "Which NFL team won Super Bowl 50?"
demo_vector = embedder.encode(QUERY_PREFIX + demo_question, normalize_embeddings=True).tolist()

filtered = client.query_points(
    collection_name=COLLECTION_NAME,
    query=demo_vector,
    query_filter=Filter(
        must=[FieldCondition(key="title", match=MatchValue(value="Super Bowl 50"))]
    ),
    limit=3,
).points

print("\nFiltered search (title = 'Super Bowl 50'):")
for p in filtered:
    print(f"  score={p.score:.3f} | doc={p.payload['document_id']} | {p.payload['text'][:90]}...")

client.close()
engine.dispose()