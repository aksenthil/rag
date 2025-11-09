## Architecture

Components:
- Streamlit UI (`app.py`): uploads, settings, QA, diagnostics, monitoring
- Ingestion (`rag/ingestion.py`): PDF text extraction (PyMuPDF)
- Chunking (`rag/chunking.py`): hybrid chunks (paragraph + sentence windows)
- Embeddings (`rag/embeddings.py`): Sentence-Transformers (all-MiniLM-L6-v2)
- Vector store (`rag/vectorstore.py`): Chroma if available; else numpy + TF‑IDF
- Retriever (`rag/retriever.py`): dense + lexical hybrid with RRF; MMR/Cross‑Encoder rerank
- LLM (`rag/llm.py`): GPT4All/llama.cpp; robust extractive fallback; anti-repetition
- Web Search (`rag/web_search.py`): DuckDuckGo + requests + BeautifulSoup
- Cache (`rag/cache.py`): diskcache
- Logging (`rag/logger.py`): rotating file logs

Dataflow:
1) Upload PDFs → extract pages → hybrid chunking
2) Embed chunks → persist vectors + TF‑IDF index
3) Query → dense retrieval + lexical retrieval → RRF merge
4) Optional rerank (MMR/Cross‑Encoder) → LLM prompt with citations
5) Optional internet fallback when no context or low similarity

Folders:
- `data/uploads/` user PDFs
- `data/chroma/` persistence
- `logs/` rotating logs
- `.cache/` diskcache data


