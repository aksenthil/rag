import os
import fitz  # PyMuPDF
from typing import List, Dict, Any
from rag.logger import get_logger

logger = get_logger(__name__)


def extract_texts_from_pdfs(paths: List[str]) -> List[Dict[str, Any]]:
	"""
	Extract text by page for each PDF file.
	Returns list of dicts: {document_id, filename, pages_text: List[str]}
	"""
	results: List[Dict[str, Any]] = []
	for path in paths:
		if not os.path.exists(path):
			logger.warning("PDF not found: %s", path)
			continue
		try:
			doc = fitz.open(path)
			pages_text = []
			for page_num in range(len(doc)):
				page = doc.load_page(page_num)
				text = page.get_text("text")
				pages_text.append(text if text else "")
				logger.info("Page %d of %s has %d chars", page_num + 1, os.path.basename(path), len(text or ""))
			doc.close()
			results.append(
				{
					"document_id": os.path.splitext(os.path.basename(path))[0],
					"filename": os.path.basename(path),
					"pages_text": pages_text,
				}
			)
			logger.info("Extracted text from %s (%d pages)", path, len(pages_text))
		except Exception as e:
			logger.exception("Failed to read PDF %s: %s", path, str(e))
	return results


