import os

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


# =====================================
# 1. Settings
# =====================================

load_dotenv()

COLLECTION_NAME = "knowledge_hub"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "qwen/qwen3.8-27b"   # بدّليه لو الاسم اتغير
TOP_K = 5

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

TEST_QUESTIONS = [
    "Which NFL team won Super Bowl 50?",
    "Where did Super Bowl 50 take place?",
    "Who is the president of Mars?",   # سؤال مالوش إجابة في الداتا
]


# =====================================
# 2. Load components
# =====================================

embedder = SentenceTransformer(EMBED_MODEL)
qdrant = QdrantClient(path="qdrant_local")
llm_client = Groq(api_key=os.environ["GROQ_API_KEY"])


# =====================================
# 3. Retriever
# =====================================

def retrieve(question: str, k: int = TOP_K):
    vector = embedder.encode(
        QUERY_PREFIX + question, normalize_embeddings=True
    ).tolist()

    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=k,
    ).points

    return [r.payload for r in results]


# =====================================
# 4. Prompt
# =====================================

SYSTEM_PROMPT = (
    "You are a question answering assistant. "
    "Answer ONLY using the provided context. "
    "If the context does not contain the answer, reply exactly: I don't know. "
    "Keep the answer short (a few words or one sentence). "
    "Do not use outside knowledge."
)

def build_prompt(question: str, contexts: list[dict]) -> str:
    context_text = "\n\n".join(
        f"[{i + 1}] ({c['title']}) {c['text']}"
        for i, c in enumerate(contexts)
    )
    return f"Context:\n{context_text}\n\nQuestion: {question}\nAnswer:"


# =====================================
# 5. LLM (قابل للتبديل: غيّري الدالة دي بس)
# =====================================

def generate(system_prompt: str, user_prompt: str) -> str:
    response = llm_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        max_tokens=150,
    )
    return response.choices[0].message.content.strip()


# =====================================
# 6. RAG
# =====================================

def ask(question: str) -> dict:
    contexts = retrieve(question)
    prompt = build_prompt(question, contexts)
    answer = generate(SYSTEM_PROMPT, prompt)
    return {"question": question, "answer": answer, "contexts": contexts}


# =====================================
# 7. Try it
# =====================================

for q in TEST_QUESTIONS:
    result = ask(q)
    print("\nQuestion:", result["question"])
    print("Answer  :", result["answer"])
    print("Sources :", [c["document_id"] for c in result["contexts"]])

qdrant.close()