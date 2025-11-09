from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple
import numpy as np
from rag.embeddings import EmbeddingModel
from rag.vectorstore import ChromaVectorStore
from rag.types import DocumentChunk, RetrievedItem
from rag.logger import get_logger

logger = get_logger(__name__)

_CROSS_ENCODER_AVAILABLE = False
try:
	from sentence_transformers import CrossEncoder  # type: ignore
	_CROSS_ENCODER_AVAILABLE = True
except Exception:
	pass
_CROSS_ENCODER = None

@dataclass
class RetrievalConfig:
	top_k: int = 5
	similarity_threshold: float = 0.55
	mode: str = "hybrid"  # "dense" | "lexical" | "hybrid"
	rerank: str = "mmr"  # "none" | "mmr" | "cross-encoder"
	mmr_lambda: float = 0.5
	candidate_k: int = 20


@dataclass
class RetrievalResults:
	chunks: List[RetrievedItem]
	max_score: Optional[float]


def _distances_to_similarities(distances: List[float]) -> List[float]:
	# Chroma distances with cosine space should be 1 - cosine_sim when using normalized
	sims = [1.0 - float(d) for d in distances]
	return sims


def retrieve_relevant_chunks(query: str, embedder: EmbeddingModel, store: ChromaVectorStore, config: RetrievalConfig) -> RetrievalResults:
	mode = (config.mode or "hybrid").lower()
	if mode == "dense":
		return _dense_only(query, embedder, store, config)
	if mode == "lexical":
		return _lexical_only(query, store, config)
	return _hybrid_rrf(query, embedder, store, config)


def _dense_only(query: str, embedder: EmbeddingModel, store: ChromaVectorStore, config: RetrievalConfig) -> RetrievalResults:
	query_emb = embedder.embed_text(query)
	resp = store.query_by_embedding(query_emb, top_k=config.top_k)
	return _results_from_resp(resp, config)


def _lexical_only(query: str, store: ChromaVectorStore, config: RetrievalConfig) -> RetrievalResults:
	resp = store.query_by_keywords(query, top_k=config.top_k)
	return _results_from_resp(resp, config, threshold=False)


def _results_from_resp(resp: Dict[str, Any], config: RetrievalConfig, threshold: bool = True) -> RetrievalResults:
	if not resp or not resp.get("ids"):
		return RetrievalResults(chunks=[], max_score=None)
	ids = resp["ids"][0]
	docs = resp["documents"][0]
	metas = resp["metadatas"][0]
	dists = resp["distances"][0]
	scores = _distances_to_similarities(dists)
	if scores:
		logger.info("Top raw scores: %s", ", ".join(f"{s:.3f}" for s in scores[: min(5, len(scores))]))
	items: List[RetrievedItem] = []
	for i in range(len(ids)):
		score = scores[i]
		if threshold and score < config.similarity_threshold:
			continue
		meta = metas[i] or {}
		chunk = DocumentChunk(
			id=ids[i],
			text=docs[i],
			source=meta.get("source", meta.get("filename", "unknown")),
			page=int(meta.get("page", -1)) if meta.get("page") is not None else -1,
			metadata=meta,
		)
		items.append(RetrievedItem(chunk=chunk, score=score))
	max_score = max(scores) if scores else None
	logger.info("Retrieved %d chunks (max_score=%.3f)", len(items), max_score if max_score is not None else -1.0)
	return RetrievalResults(chunks=items, max_score=max_score)


def _hybrid_rrf(query: str, embedder: EmbeddingModel, store: ChromaVectorStore, config: RetrievalConfig) -> RetrievalResults:
	# Get both rankings
	candidate_k = max(config.top_k, config.candidate_k or (config.top_k * 2))
	dense_resp = _dense_only(query, embedder, store, RetrievalConfig(top_k=candidate_k, similarity_threshold=0.0, mode="dense"))
	lex_resp = _lexical_only(query, store, RetrievalConfig(top_k=candidate_k, similarity_threshold=0.0, mode="lexical"))

	# Build rank maps by id
	k = 60.0
	ranks: Dict[str, float] = {}
	id_to_item: Dict[str, RetrievedItem] = {}

	for rank, item in enumerate(dense_resp.chunks, start=1):
		score = 1.0 / (k + rank)
		ranks[item.chunk.id] = ranks.get(item.chunk.id, 0.0) + score
		id_to_item[item.chunk.id] = item

	for rank, item in enumerate(lex_resp.chunks, start=1):
		score = 1.0 / (k + rank)
		ranks[item.chunk.id] = ranks.get(item.chunk.id, 0.0) + score
		if item.chunk.id not in id_to_item:
			id_to_item[item.chunk.id] = item

	# Sort by combined score
	sorted_ids = sorted(ranks.keys(), key=lambda i: -ranks[i])[: config.top_k]
	items: List[RetrievedItem] = []
	for cid in sorted_ids:
		item = id_to_item[cid]
		# apply similarity threshold only if we have a dense score and it's too low
		if item.score < config.similarity_threshold:
			# still allow if lexical placed it highly: keep first few
			if len(items) >= config.top_k // 2:
				continue
		items.append(item)
	logger.info("Hybrid RRF merged %d dense + %d lexical into %d", len(dense_resp.chunks), len(lex_resp.chunks), len(items))
	# Rerank
	items = _maybe_rerank(query, items, embedder, config)
	max_score = max([it.score for it in items], default=None)
	return RetrievalResults(chunks=items[: config.top_k], max_score=max_score)


def _maybe_rerank(query: str, items: List[RetrievedItem], embedder: EmbeddingModel, config: RetrievalConfig) -> List[RetrievedItem]:
	mode = (config.rerank or "none").lower()
	if not items:
		return items
	if mode == "none":
		return items
	if mode == "mmr":
		return _mmr_rerank(query, items, embedder, top_k=config.top_k, lambda_mult=config.mmr_lambda)
	if mode == "cross-encoder" and _CROSS_ENCODER_AVAILABLE:
		try:
			return _cross_encoder_rerank(query, items, top_k=config.top_k)
		except Exception:
			logger.warning("Cross-encoder rerank failed; falling back to MMR")
			return _mmr_rerank(query, items, embedder, top_k=config.top_k, lambda_mult=config.mmr_lambda)
	return items


def _mmr_rerank(query: str, items: List[RetrievedItem], embedder: EmbeddingModel, top_k: int, lambda_mult: float = 0.5) -> List[RetrievedItem]:
	lmbd = max(0.0, min(1.0, lambda_mult))
	# Embed query and items
	query_emb = np.array(embedder.embed_text(query), dtype=float)
	doc_texts = [it.chunk.text for it in items]
	doc_embs = np.array(embedder.embed_texts(doc_texts), dtype=float)
	# Normalize
	def _norm(x: np.ndarray) -> np.ndarray:
		return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)
	qn = _norm(query_emb)
	dn = _norm(doc_embs)
	# Similarity to query
	sim_to_query = (dn @ qn).reshape(-1)
	# Greedy selection maximizing MMR
	selected: List[int] = []
	candidates = list(range(len(items)))
	while candidates and len(selected) < top_k:
		if not selected:
			best = int(np.argmax(sim_to_query[candidates]))
			selected.append(candidates.pop(best))
			continue
		max_scores = []
		for idx_c, c in enumerate(candidates):
			sim_div = max((dn[c] @ dn[s] for s in selected), default=0.0)
			score = lmbd * sim_to_query[c] - (1.0 - lmbd) * sim_div
			max_scores.append((idx_c, score))
		best_idx, _ = max(max_scores, key=lambda x: x[1])
		selected.append(candidates.pop(best_idx))
	# Return selected in that order, then fill up with remaining if needed
	reordered = [items[i] for i in selected]
	if len(reordered) < top_k:
		for c in candidates[: top_k - len(reordered)]:
			reordered.append(items[c])
	return reordered


def _get_cross_encoder() -> Optional["CrossEncoder"]:
	global _CROSS_ENCODER
	if _CROSS_ENCODER is not None:
		return _CROSS_ENCODER
	if not _CROSS_ENCODER_AVAILABLE:
		return None
	try:
		_CROSS_ENCODER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
		return _CROSS_ENCODER
	except Exception as e:
		logger.warning("Failed to load CrossEncoder: %s", str(e))
		return None


def _cross_encoder_rerank(query: str, items: List[RetrievedItem], top_k: int) -> List[RetrievedItem]:
	model = _get_cross_encoder()
	if model is None:
		return items
	pairs = [(query, it.chunk.text) for it in items]
	scores = model.predict(pairs)
	# Attach and sort by score
	scored: List[Tuple[int, float]] = [(i, float(scores[i])) for i in range(len(items))]
	scored.sort(key=lambda x: -x[1])
	reordered = [items[i] for (i, _) in scored[:top_k]]
	return reordered


