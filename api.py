import json
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from groq import Groq
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

load_dotenv(Path(__file__).parent / ".env")


# =====================================
# 1. Settings
# =====================================

COLLECTION_NAME = "knowledge_hub"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")
QDRANT_PATH = os.getenv("QDRANT_PATH", "qdrant_local")

CANDIDATES = 20
RRF_K = 60
MIN_CHUNK_LENGTH = 30

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

SYSTEM_PROMPT = (
    "You are a question answering assistant. "
    "Answer ONLY using the provided context. "
    "If the context does not contain the answer, reply exactly: I don't know. "
    "Keep the answer short (a few words or one sentence). "
    "Do not use outside knowledge."
)

state = {}
qdrant_lock = threading.Lock()


def tokenize(s: str):
    return re.findall(r"\w+", s.lower())


# =====================================
# 2. Startup: load everything once
# =====================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    chunks = []
    with open(Path("data") / "chunks.jsonl", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if len(c["text"]) >= MIN_CHUNK_LENGTH:
                chunks.append(c)

    state["chunk_ids"] = [c["chunk_id"] for c in chunks]
    state["by_id"] = {c["chunk_id"]: c for c in chunks}
    state["bm25"] = BM25Okapi(
        [tokenize(f"{c['title']} {c['text']}") for c in chunks]
    )
    state["embedder"] = SentenceTransformer(EMBED_MODEL)
    state["reranker"] = CrossEncoder(RERANK_MODEL)
    state["qdrant"] = QdrantClient(path=QDRANT_PATH)
    state["llm"] = Groq(api_key=os.environ["GROQ_API_KEY"])
    print("Ready. Chunks:", len(chunks))

    yield

    state["qdrant"].close()


app = FastAPI(title="KnowledgeHub RAG", lifespan=lifespan)


# =====================================
# 3. Retrieval: Hybrid + Rerank
# =====================================

def retrieve(question: str, top_k: int):
    by_id = state["by_id"]

    vector = state["embedder"].encode(
        QUERY_PREFIX + question, normalize_embeddings=True
    ).tolist()

    with qdrant_lock:
        points = state["qdrant"].query_points(
            collection_name=COLLECTION_NAME, query=vector, limit=CANDIDATES
        ).points
    dense_ids = [p.payload["chunk_id"] for p in points]

    scores = state["bm25"].get_scores(tokenize(question))
    top = np.argsort(scores)[::-1][:CANDIDATES]
    bm25_ids = [state["chunk_ids"][j] for j in top]

    fused = {}
    for ranking in (dense_ids, bm25_ids):
        for rank, cid in enumerate(ranking, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
    candidate_ids = sorted(fused, key=fused.get, reverse=True)[:CANDIDATES]

    pairs = [
        (question, f"{by_id[c]['title']}: {by_id[c]['text']}")
        for c in candidate_ids
    ]
    rerank_scores = state["reranker"].predict(pairs)
    order = np.argsort(rerank_scores)[::-1][:top_k]

    return [
        {**by_id[candidate_ids[j]], "score": float(rerank_scores[j])}
        for j in order
    ]


# =====================================
# 4. Generation
# =====================================

def generate(question: str, contexts: list) -> str:
    context_text = "\n\n".join(
        f"[{i + 1}] ({c['title']}) {c['text']}" for i, c in enumerate(contexts)
    )
    user_prompt = f"Context:\n{context_text}\n\nQuestion: {question}\nAnswer:"

    last_error = None
    for attempt in range(2):
        try:
            response = state["llm"].chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                max_tokens=1024,
            )
            text = response.choices[0].message.content or ""
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
            return text.strip()
        except Exception as e:
            last_error = e
            time.sleep(5)
    raise RuntimeError(str(last_error))


# =====================================
# 5. API
# =====================================

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(5, ge=1, le=10)


class Source(BaseModel):
    document_id: int
    title: str
    text: str
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    latency_seconds: float


@app.get("/health")
def health():
    return {"status": "ok", "llm_model": LLM_MODEL}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    started = time.time()
    contexts = retrieve(request.question, request.top_k)

    try:
        answer = generate(request.question, contexts)
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=f"LLM error: {e}")

    return AskResponse(
        answer=answer,
        sources=[
            Source(
                document_id=c["document_id"],
                title=c["title"],
                text=c["text"],
                score=c["score"],
            )
            for c in contexts
        ],
        latency_seconds=round(time.time() - started, 2),
    )