## Performance Tuning

Embedding/Index:
- Keep sentence-transformers model small for CPU inference (all-MiniLM-L6-v2).
- Embeddings stored as normalized float32; queries normalize once.

Chunking:
- Hybrid chunking: paragraphs (max_tokens≈480, overlap≈40) + sentence windows (window=4, stride=3).
- For highly repetitive docs, increase stride to reduce index bloat.

Retriever:
- Hybrid (dense + TF‑IDF) with RRF generally performs robustly.
- Candidate pool size: 20–40; larger improves recall but increases latency.
- Rerank: MMR (λ≈0.5) or Cross‑Encoder (better precision, slower).

LLM:
- Use GPT4All with a 7B instruct model; increase target sentences for longer answers.

System:
- SSD recommended for faster persistence.
- Avoid very large PDFs or compress them; OCR ahead of time if scanned.


