## Configuration

In-app Sidebar:
- Collection name
- Internet fallback toggle
- Retrieval: top‑k, similarity threshold, retriever mode (hybrid/dense/lexical), rerank mode (mmr/cross-encoder/none), MMR lambda, candidate pool size
- LLM: backend, model path/name, answer style, target sentences
- Maintenance: clear vector DB/cache/logs; view logs

Environment (optional):
- Port via `.streamlit/config.toml` or `PORT`
- GPT4All model name (local in `%USERPROFILE%/.cache/gpt4all/`)
- llama.cpp `LLAMA_CPP_MODEL` absolute path


