import json
import os
import re
import time
from pathlib import Path
from typing import List, TypedDict

from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import END, START, StateGraph
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

load_dotenv(Path(__file__).parent / ".env")


# =====================================
# 1. Settings
# =====================================

COLLECTION_NAME = "knowledge_hub"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "qwen/qwen3.8-27b"      # للإجابة النهائية
HELPER_MODEL = LLM_MODEL            # للتحليل والتقييم وإعادة الصياغة (ممكن تحطي موديل أخف)
TOP_K = 5
MAX_RETRIES = 1                     # عدد مرات إعادة البحث

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

ANSWER_SYSTEM_PROMPT = (
    "You are a question answering assistant. "
    "Answer ONLY using the provided context. "
    "If the context does not contain the answer, reply exactly: I don't know. "
    "Keep the answer short (a few words or one sentence). "
    "Do not use outside knowledge."
)


# =====================================
# 2. Components
# =====================================

embedder = SentenceTransformer(EMBED_MODEL)
qdrant = QdrantClient(path="qdrant_local")
llm = Groq(api_key=os.environ["GROQ_API_KEY"])


def call_llm(model: str, system: str, user: str, max_tokens: int = 1024) -> str:
    last_error = None
    for attempt in range(3):
        try:
            response = llm.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0,
                max_tokens=max_tokens,
            )
            text = response.choices[0].message.content or ""
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
            return text.strip()
        except Exception as e:
            last_error = e
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"LLM call failed: {last_error}")


def format_context(contexts: List[dict]) -> str:
    return "\n\n".join(
        f"[{i + 1}] ({c['title']}) {c['text']}" for i, c in enumerate(contexts)
    )


# =====================================
# 3. State (الذاكرة اللي بتتنقل بين الـ nodes)
# =====================================

class RAGState(TypedDict):
    question: str
    search_query: str
    needs_retrieval: bool
    contexts: List[dict]
    relevant: bool
    retries: int
    answer: str


# =====================================
# 4. Nodes
# =====================================

def analyze_query(state: RAGState) -> dict:
    system = (
        "You decide if a user message needs a knowledge base search. "
        "Reply with JSON only, no extra text: "
        '{"needs_retrieval": true or false} '
        "Use false ONLY for greetings, thanks, or small talk with no question. "
        "Any question, even a strange one or one you cannot answer, must be true."
    )
    raw = call_llm(HELPER_MODEL, system, state["question"], max_tokens=512)

    needs = True
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            needs = bool(json.loads(match.group(0)).get("needs_retrieval", True))
        except json.JSONDecodeError:
            pass

    # أول بحث بالسؤال الأصلي، وإعادة الصياغة بس في rewrite_query
    return {"needs_retrieval": needs, "search_query": state["question"]}


def retrieve(state: RAGState) -> dict:
    vector = embedder.encode(
        QUERY_PREFIX + state["search_query"], normalize_embeddings=True
    ).tolist()

    points = qdrant.query_points(
        collection_name=COLLECTION_NAME, query=vector, limit=TOP_K
    ).points

    return {"contexts": [p.payload for p in points]}


def grade_documents(state: RAGState) -> dict:
    system = (
        "You grade retrieved passages. Decide whether the passages contain the "
        "information needed to answer the question. Reply with exactly one word: "
        "yes or no."
    )
    user = (
        f"Question: {state['question']}\n\n"
        f"Passages:\n{format_context(state['contexts'])}"
    )
    verdict = call_llm(HELPER_MODEL, system, user, max_tokens=512).lower()
    return {"relevant": "yes" in verdict[:10]}


def rewrite_query(state: RAGState) -> dict:
    system = (
        "A search with the query below did not find the answer. Write a different "
        "search query for the same question, using other keywords or synonyms. "
        "Reply with the query only."
    )
    user = f"Question: {state['question']}\nPrevious query: {state['search_query']}"
    new_query = call_llm(HELPER_MODEL, system, user, max_tokens=512)
    return {
        "search_query": new_query or state["search_query"],
        "retries": state["retries"] + 1,
    }


def generate(state: RAGState) -> dict:
    if not state["needs_retrieval"]:
        return {"answer": "I answer factual questions about the knowledge base."}

    user = (
        f"Context:\n{format_context(state['contexts'])}\n\n"
        f"Question: {state['question']}\nAnswer:"
    )
    return {"answer": call_llm(LLM_MODEL, ANSWER_SYSTEM_PROMPT, user)}


# =====================================
# 5. Routing (القرارات)
# =====================================

def route_after_analyze(state: RAGState) -> str:
    return "retrieve" if state["needs_retrieval"] else "generate"


def route_after_grade(state: RAGState) -> str:
    if state["relevant"]:
        return "generate"
    if state["retries"] < MAX_RETRIES:
        return "rewrite_query"
    return "generate"


# =====================================
# 6. Build the graph
# =====================================

workflow = StateGraph(RAGState)

workflow.add_node("analyze_query", analyze_query)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("generate", generate)

workflow.add_edge(START, "analyze_query")
workflow.add_conditional_edges(
    "analyze_query", route_after_analyze,
    {"retrieve": "retrieve", "generate": "generate"},
)
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents", route_after_grade,
    {"generate": "generate", "rewrite_query": "rewrite_query"},
)
workflow.add_edge("rewrite_query", "retrieve")
workflow.add_edge("generate", END)

graph = workflow.compile()


def ask_graph(question: str) -> dict:
    return graph.invoke({
        "question": question,
        "search_query": question,
        "needs_retrieval": True,
        "contexts": [],
        "relevant": False,
        "retries": 0,
        "answer": "",
    })


# =====================================
# 7. Demo
# =====================================

if __name__ == "__main__":
    demo_questions = [
        "Which NFL team won Super Bowl 50?",
        "Who is the president of Mars?",
        "Hi!",
    ]

    for q in demo_questions:
        result = ask_graph(q)
        print("\nQuestion :", q)
        print("Answer   :", result["answer"])
        print("Retrieved:", result["needs_retrieval"],
              "| relevant:", result["relevant"],
              "| retries:", result["retries"])
        if result["contexts"]:
            print("Sources  :", [c["document_id"] for c in result["contexts"]])

    # رسم الـ graph (للـ README): الصقيه في mermaid.live
    print("\n--- Mermaid diagram ---")
    print(graph.get_graph().draw_mermaid())

    qdrant.close()