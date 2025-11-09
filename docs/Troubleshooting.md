## Troubleshooting

Dependencies:
- Windows build failures (llama-cpp, chroma-hnswlib): use the numpy-backed store (default) and GPT4All backend.
- SSL errors (GPT4All downloads): downloads are disabled; place the model under `%USERPROFILE%\.cache\gpt4all\`.

No/poor retrieval:
- Use Diagnostics → Scan PDFs to check per-page chars.
- If zeros, the PDF is likely scanned; see OCR.md.
- Increase candidate pool and lower similarity threshold slightly (e.g., 0.45).
- Try hybrid + MMR rerank.

Repetition in answers:
- Decoding controls (repeat penalty) are enabled; ensure context is deduplicated (it is by source+page).

Performance:
- Reduce small window stride/size if too many chunks.
- Lower candidate pool if latency is high.


