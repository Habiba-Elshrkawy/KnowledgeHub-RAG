# KnowledgeHub RAG

End-to-end Retrieval-Augmented Generation system over ~21K Wikipedia
paragraphs (SQuAD), built with SQL Server, Qdrant, LangGraph, FastAPI
and Streamlit. Answers come only from retrieved sources; unanswerable
questions return "I don't know".

## Architecture

```
Hugging Face (SQuAD) -> CSV -> SQL Server (source of truth, evaluation, logs)
                                   |
                       cleaning + chunking (LangChain, 500 chars, 50 overlap)
                                   |
                  BGE-small embeddings -> Qdrant (46,016 vectors)

Question -> Dense (Qdrant) + BM25 -> RRF fusion (20)
         -> Cross-Encoder rerank -> top 5 -> LLM (Groq) -> answer + sources
```

## Results

All numbers are measured on this project's own evaluation questions
(SQuAD validation split). Sample sizes differ between experiments, so
compare rows only within the same table.

**Retrieval baseline (dense search), 10,570 questions**

| Hit Rate@5 | Answer Hit@5 | MRR |
|---|---|---|
| 0.840 | 0.837 | 0.722 |

**Retrieval methods, 100-question sample**

| Method | Hit@5 | AnswerHit@5 | MRR |
|---|---|---|---|
| Dense | 0.89 | 0.88 | 0.754 |
| BM25 | 0.89 | 0.85 | 0.797 |
| Hybrid (RRF) | 0.92 | 0.91 | 0.810 |
| Hybrid + Rerank | 0.99 | 0.95 | 0.925 |

**Answer quality, Basic RAG, 150-question sample (dense retrieval)**

| Exact Match | F1 | Answer in context | Abstain |
|---|---|---|---|
| 0.52 | 0.69 | 0.85 | 0.17 |

Notes:
- The 100- and 150-question samples are small (one question = 1 point /
  0.7 points), so small differences are within noise; the reranking gain
  is large enough to be unlikely to be noise but should be confirmed on
  a larger sample.
- Exact Match is strict: only one reference answer is stored per question.
- LangGraph (query analysis, document grading, one retry) is implemented
  in `rag_graph.py`. On a 20-question check it matched Basic RAG with no
  measurable gain, so it is not used in the API.

## Project structure

| File | Purpose |
|---|---|
| `01_Load_dataset.py`, `02_prepare_data.py` | Download SQuAD, build documents and evaluation CSVs |
| `03_test_connection.py`, `04_load_data.py` | Load data into SQL Server |
| `05_chunk_documents.py` | Read from SQL Server, clean, chunk |
| `06_embed_and_search.py` | Embed chunks into Qdrant |
| `07_evaluate_retrieval.py` | Retrieval baseline (Hit Rate, MRR) |
| `08_basic_rag.py`, `09_evaluate_rag.py` | Basic RAG and its evaluation (EM, F1) |
| `rag_graph.py` | LangGraph version |
| `11_advanced_retrieval.py` | Dense vs BM25 vs Hybrid vs Rerank comparison |
| `api.py`, `streamlit_app.py` | FastAPI backend and chat UI |

## Run it

1. Install dependencies: `pip install -r requirements.txt`
2. Create a `.env` with `GROQ_API_KEY=...` (and optionally `LLM_MODEL=...`).
3. Build the data (needs SQL Server): run scripts `02` -> `04` -> `05` -> `06`.
4. Start the app:

```bash
uvicorn api:app --port 8000
streamlit run streamlit_app.py
```

## Design decisions

- **SQL Server** holds the documents, evaluation questions and run
  results, so Qdrant can be rebuilt from it at any time.
- **Qdrant in local mode** to keep resource use low; it is not
  recommended above ~20K points, which is the limit this project exceeds.
- **Hybrid + rerank** because dense retrieval ranked the right passage
  first only part of the time (MRR 0.75 -> 0.93 in the experiment above).
- **Strict prompt** so the model answers only from context.