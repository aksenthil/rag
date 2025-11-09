import math
import re
import uuid
from typing import List
from rag.types import DocumentChunk
from rag.logger import get_logger

logger = get_logger(__name__)


def _approx_token_count(text: str) -> int:
	# Simple whitespace token approximation
	return max(1, len(text.split()))


def _split_to_paragraphs(text: str) -> List[str]:
	# Split on blank lines or line breaks
	paras = re.split(r"\n\s*\n|(?:\r?\n){1,}", text)
	return [p.strip() for p in paras if p and p.strip()]


def _split_to_sentences(text: str) -> List[str]:
	# Lightweight sentence splitter using punctuation heuristics
	sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|[\r\n]+", text)
	return [s.strip() for s in sentences if s and len(s.strip()) > 1]


def _merge_with_overlap(blocks: List[str], max_tokens: int, overlap: int) -> List[str]:
	chunks: List[str] = []
	current: List[str] = []
	current_tokens = 0

	for block in blocks:
		bt = _approx_token_count(block)
		if current_tokens + bt <= max_tokens:
			current.append(block)
			current_tokens += bt
		else:
			if current:
				chunks.append("\n\n".join(current))
			# Start new with overlap from previous
			if overlap > 0 and chunks:
				prev = chunks[-1].split()
				overlap_tokens = prev[-overlap:]
				current = [" ".join(overlap_tokens), block]
				current_tokens = len(overlap_tokens) + bt
			else:
				current = [block]
				current_tokens = bt
	# flush
	if current:
		chunks.append("\n\n".join(current))
	return chunks


def chunk_document(document_id: str, filename: str, pages: List[str], max_tokens: int = 500, overlap: int = 50) -> List[DocumentChunk]:
	all_chunks: List[DocumentChunk] = []
	for page_index, page_text in enumerate(pages, start=1):
		paras = _split_to_paragraphs(page_text)
		if not paras:
			logger.info("No paragraphs found on page %d of %s", page_index, filename)
			continue
		page_chunks = _merge_with_overlap(paras, max_tokens=max_tokens, overlap=overlap)
		logger.info("Document %s page %d: %d paragraphs -> %d chunks", filename, page_index, len(paras), len(page_chunks))
		for c in page_chunks:
			chunk_id = str(uuid.uuid4())
			all_chunks.append(
				DocumentChunk(
					id=chunk_id,
					text=c,
					source=filename,
					page=page_index,
					metadata={"document_id": document_id, "filename": filename, "page": page_index},
				)
			)
	logger.info("Total chunks created for %s: %d", filename, len(all_chunks))
	return all_chunks


def chunk_document_hybrid(
	document_id: str,
	filename: str,
	pages: List[str],
	max_tokens: int = 500,
	overlap: int = 50,
	small_chunk_tokens: int = 200,
	sentence_window: int = 5,
	sentence_stride: int = 2,
) -> List[DocumentChunk]:
	"""
	Hybrid chunking:
	- Paragraph-based chunks with overlap (coarse)
	- Sentence sliding windows (fine)
	Deduplicates resulting chunks by normalized text.
	"""
	coarse = chunk_document(document_id, filename, pages, max_tokens=max_tokens, overlap=overlap)
	fine: List[DocumentChunk] = []

	for page_index, page_text in enumerate(pages, start=1):
		sents = _split_to_sentences(page_text)
		if not sents:
			continue
		start = 0
		while start < len(sents):
			window = sents[start : start + sentence_window]
			if not window:
				break
			text = " ".join(window).strip()
			# shrink if too long
			while _approx_token_count(text) > small_chunk_tokens and len(window) > 1:
				window = window[:-1]
				text = " ".join(window).strip()
			if text:
				fine.append(
					DocumentChunk(
						id=str(uuid.uuid4()),
						text=text,
						source=filename,
						page=page_index,
						metadata={"document_id": document_id, "filename": filename, "page": page_index, "chunk_type": "sentence"},
					)
				)
			start += max(1, sentence_stride)

	# Deduplicate by normalized text
	seen = set()
	union: List[DocumentChunk] = []
	for c in coarse + fine:
		key = " ".join(c.text.split())
		if key in seen:
			continue
		seen.add(key)
		union.append(c)
	logger.info("Hybrid chunking created %d coarse + %d fine = %d unique chunks for %s", len(coarse), len(fine), len(union), filename)
	return union


