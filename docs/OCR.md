## OCR for Scanned PDFs

If Diagnostics shows near-zero characters per page, your PDFs are scanned images.

Option A: Preprocess PDFs with OCR outside the app (recommended).
- Use tools like Tesseract, Adobe OCR, or cloud OCR to generate text PDFs.

Option B: Add OCR to ingestion (optional code change):
- Install: `pip install pytesseract pdf2image`
- Ensure Tesseract is installed on your OS.
- Modify `rag/ingestion.py` to run OCR when `page.get_text("text")` is empty.

Note: OCR increases latency and CPU usage; cache results.


