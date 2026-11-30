import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="KnowledgeHub RAG", page_icon="📚")
st.title("📚 KnowledgeHub RAG")
st.caption("Hybrid search + reranking + LLM, answering only from the retrieved sources.")

top_k = st.sidebar.slider("Sources to retrieve", 1, 10, 5)

if "history" not in st.session_state:
    st.session_state.history = []

for item in st.session_state.history:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        st.write(item["answer"])
        st.caption(f"{item['latency']} s")
        with st.expander("Sources"):
            for s in item["sources"]:
                st.markdown(f"**{s['title']}** (doc {s['document_id']}, score {s['score']:.2f})")
                st.write(s["text"])

question = st.chat_input("Ask a question...")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching and thinking..."):
            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question, "top_k": top_k},
                    timeout=120,
                )
                response.raise_for_status()
                data = response.json()
            except Exception as e:
                st.error(f"Request failed: {e}")
                st.stop()

        st.write(data["answer"])
        st.caption(f"{data['latency_seconds']} s")
        with st.expander("Sources"):
            for s in data["sources"]:
                st.markdown(f"**{s['title']}** (doc {s['document_id']}, score {s['score']:.2f})")
                st.write(s["text"])

    st.session_state.history.append({
        "question": question,
        "answer": data["answer"],
        "latency": data["latency_seconds"],
        "sources": data["sources"],
    })