import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


# =====================================
# 1. Settings
# =====================================

COLLECTION_NAME = "knowledge_hub"
MODEL_NAME = "BAAI/bge-small-en-v1.5"   # 384 dimensions
BATCH_SIZE = 64
SAMPLE_SIZE = None         # عدد الـ documents؛ خليها None لكل الداتا
MIN_CHUNK_LENGTH = 30      # نتجاهل الـ chunks القصيرة جداً
REBUILD = False            # خليها True لو عايزة تعيدي بناء الـ collection من الصفر

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

TEST_QUESTIONS = [
    "Which NFL team won Super Bowl 50?",
    "Where did Super Bowl 50 take place?",
]


# =====================================
# 2. Load Model and Qdrant
# =====================================

model = SentenceTransformer(MODEL_NAME)
vector_size = model.get_sentence_embedding_dimension()
print("Vector size:", vector_size)

client = QdrantClient(path="qdrant_local")


# =====================================
# 3. Build Collection (only if needed)
# =====================================

if REBUILD and client.collection_exists(COLLECTION_NAME):
    client.delete_collection(COLLECTION_NAME)

if not client.collection_exists(COLLECTION_NAME):

    # --- Load chunks ---
    chunks = []
    with open(Path("data") / "chunks.jsonl", encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            if len(chunk["text"]) >= MIN_CHUNK_LENGTH:
                chunks.append(chunk)

    if SAMPLE_SIZE:
        allowed = set(sorted({c["document_id"] for c in chunks})[:SAMPLE_SIZE])
        chunks = [c for c in chunks if c["document_id"] in allowed]

    print("Chunks to embed:", len(chunks))

    # --- Create collection ---
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )

    # --- Embed and upload in batches ---
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        texts = [f"{c['title']}: {c['text']}" for c in batch]
        vectors = model.encode(texts, normalize_embeddings=True)

        points = [
            PointStruct(
                id=start + i,
                vector=vectors[i].tolist(),
                payload={
                    "chunk_id": c["chunk_id"],
                    "document_id": c["document_id"],
                    "title": c["title"],
                    "chunk_index": c["chunk_index"],
                    "text": c["text"],
                },
            )
            for i, c in enumerate(batch)
        ]

        client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"Uploaded {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}")

    print("Build finished.")

else:
    print("Collection already exists. Skipping embeddings.")

print("Points in collection:", client.count(COLLECTION_NAME).count)


# =====================================
# 4. Test Semantic Search
# =====================================

for question in TEST_QUESTIONS:
    vector = model.encode(QUERY_PREFIX + question, normalize_embeddings=True).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=3,
    ).points

    print("\nQuestion:", question)
    for r in results:
        print(
            f"  score={r.score:.3f} | doc={r.payload['document_id']} | "
            f"{r.payload['text'][:120]}..."
        )

client.close()