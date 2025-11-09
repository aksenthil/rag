from typing import List, Dict, Any, Optional, Tuple
import os
import json
import numpy as np
from rag.types import DocumentChunk
from rag.logger import get_logger

logger = get_logger(__name__)

try:
	import chromadb  # type: ignore
	_CHROMA_AVAILABLE = True
except Exception:
	_CHROMA_AVAILABLE = False

# Lexical index (TF-IDF) deps
import joblib  # type: ignore
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
from sklearn.metrics.pairwise import cosine_similarity  # type: ignore
from scipy import sparse  # type: ignore


def _cosine_sim_matrix(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
	# Assumes matrix rows are already L2-normalized. Normalize query once.
	qn = query_vec.astype(np.float32)
	qn = qn / (np.linalg.norm(qn) + 1e-12)
	return matrix @ qn


class ChromaVectorStore:
	"""
	Wrapper that uses ChromaDB if available; otherwise falls back to a simple
	local numpy-backed store persisted to disk. Interface is kept compatible.
	"""
	def __init__(self, persist_dir: str, collection_name: str = "documents") -> None:
		self.persist_dir = persist_dir
		self.collection_name = collection_name
		self._use_chroma = False

		if _CHROMA_AVAILABLE:
			try:
				self._client = chromadb.PersistentClient(path=persist_dir)  # type: ignore
				self._collection = self._client.get_or_create_collection(
					name=self.collection_name,
					metadata={"hnsw:space": "cosine"},
				)
				self._use_chroma = True
				logger.info("Using ChromaDB backend for vector store.")
			except Exception as e:
				logger.warning("Chroma init failed, using numpy store. Reason: %s", str(e))

		if not self._use_chroma:
			# numpy-backed store setup
			self._dir = os.path.join(self.persist_dir, f"{self.collection_name}_np")
			os.makedirs(self._dir, exist_ok=True)
			self._emb_path = os.path.join(self._dir, "embeddings.npy")
			self._meta_path = os.path.join(self._dir, "meta.jsonl")
			self._tfidf_vec_path = os.path.join(self._dir, "tfidf_vectorizer.pkl")
			self._tfidf_mtx_path = os.path.join(self._dir, "tfidf_matrix.npz")
			# lazy load on demand
			self._embeddings: Optional[np.ndarray] = None
			self._metas: List[Dict[str, Any]] = []
			self._documents: List[str] = []
			self._ids: List[str] = []
			self._tfidf_vectorizer: Optional[TfidfVectorizer] = None
			self._tfidf_matrix: Optional[sparse.spmatrix] = None
			self._loaded = False
			logger.info("Using numpy-backed vector store at %s", self._dir)

	def _np_load(self) -> None:
		if self._loaded:
			return
		if os.path.exists(self._emb_path):
			self._embeddings = np.load(self._emb_path).astype(np.float32)
		else:
			self._embeddings = np.zeros((0, 384), dtype=np.float32)  # default dim; will grow dynamically
		if os.path.exists(self._meta_path):
			with open(self._meta_path, "r", encoding="utf-8") as f:
				for line in f:
					obj = json.loads(line)
					self._metas.append(obj["meta"])
					self._documents.append(obj["text"])
					self._ids.append(obj["id"])
		# Load TF-IDF if present
		if os.path.exists(self._tfidf_vec_path):
			try:
				self._tfidf_vectorizer = joblib.load(self._tfidf_vec_path)
			except Exception:
				self._tfidf_vectorizer = None
		if os.path.exists(self._tfidf_mtx_path):
			try:
				self._tfidf_matrix = sparse.load_npz(self._tfidf_mtx_path)
			except Exception:
				self._tfidf_matrix = None
		self._loaded = True

	def _np_save(self) -> None:
		assert self._embeddings is not None
		np.save(self._emb_path, self._embeddings.astype(np.float32))
		with open(self._meta_path, "w", encoding="utf-8") as f:
			for idx, meta in enumerate(self._metas):
				record = {"id": self._ids[idx], "meta": meta, "text": self._documents[idx]}
				f.write(json.dumps(record, ensure_ascii=False) + "\n")
		# Save TF-IDF if available
		if self._tfidf_vectorizer is not None and self._tfidf_matrix is not None:
			try:
				joblib.dump(self._tfidf_vectorizer, self._tfidf_vec_path)
				sparse.save_npz(self._tfidf_mtx_path, self._tfidf_matrix)
			except Exception:
				logger.debug("Failed to persist TF-IDF index; will rebuild on next add.")

	def reset(self) -> None:
		if self._use_chroma:
			try:
				self._client.delete_collection(self.collection_name)  # type: ignore
			except Exception:
				pass
			self._collection = self._client.get_or_create_collection(  # type: ignore
				name=self.collection_name,
				metadata={"hnsw:space": "cosine"},
			)
		else:
			# reset numpy store
			self._loaded = False
			if os.path.exists(self._emb_path):
				try:
					os.remove(self._emb_path)
				except Exception:
					pass
			if os.path.exists(self._meta_path):
				try:
					os.remove(self._meta_path)
				except Exception:
					pass
			for p in [self._tfidf_vec_path, self._tfidf_mtx_path]:
				if os.path.exists(p):
					try:
						os.remove(p)
					except Exception:
						pass
			self._embeddings = np.zeros((0, 384), dtype=np.float32)
			self._metas = []
			self._documents = []
			self._ids = []
			self._tfidf_vectorizer = None
			self._tfidf_matrix = None

	def count(self) -> int:
		if self._use_chroma:
			try:
				return self._collection.count()  # type: ignore
			except Exception:
				return 0
		else:
			self._np_load()
			return len(self._documents)

	def _rebuild_tfidf(self) -> None:
		self._np_load()
		if not self._documents:
			self._tfidf_vectorizer = None
			self._tfidf_matrix = None
			return
		self._tfidf_vectorizer = TfidfVectorizer(stop_words="english", max_df=0.9, ngram_range=(1, 2))
		self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(self._documents)
		logger.info("TF-IDF index built with %d documents and %d terms", len(self._documents), self._tfidf_matrix.shape[1])
		self._np_save()

	def add_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> None:
		if self._use_chroma:
			self._collection.add(  # type: ignore
				ids=[c.id for c in chunks],
				embeddings=embeddings,
				metadatas=[{**c.metadata, "source": c.source, "page": c.page} for c in chunks],
				documents=[c.text for c in chunks],
			)
		else:
			self._np_load()
			new_emb = np.array(embeddings, dtype=np.float32)
			# L2-normalize once for faster cosine similarity at query time
			norms = np.linalg.norm(new_emb, axis=1, keepdims=True) + 1e-12
			new_emb = new_emb / norms
			if self._embeddings is None or self._embeddings.size == 0:
				self._embeddings = new_emb
			else:
				if new_emb.shape[1] != self._embeddings.shape[1]:
					# resize to match dimension
					d = self._embeddings.shape[1]
					new_d = new_emb.shape[1]
					if new_d < d:
						pad = np.zeros((new_emb.shape[0], d - new_d), dtype=np.float32)
						new_emb = np.hstack([new_emb, pad])
					elif new_d > d:
						pad = np.zeros((self._embeddings.shape[0], new_d - d), dtype=np.float32)
						self._embeddings = np.hstack([self._embeddings, pad])
				self._embeddings = np.vstack([self._embeddings, new_emb])
			for c in chunks:
				self._ids.append(c.id)
				self._documents.append(c.text)
				self._metas.append({**c.metadata, "source": c.source, "page": c.page})
			# rebuild lexical index after add
			self._rebuild_tfidf()

	def query_by_embedding(self, embedding: List[float], top_k: int = 5) -> Dict[str, Any]:
		if self._use_chroma:
			return self._collection.query(  # type: ignore
				query_embeddings=[embedding],
				n_results=top_k,
				include=["distances", "metadatas", "documents", "ids"],
			)
		else:
			self._np_load()
			if self._embeddings is None or self._embeddings.size == 0:
				return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
			vec = np.array(embedding, dtype=np.float32)
			# adjust dimension if needed
			d = self._embeddings.shape[1]
			if vec.shape[0] < d:
				vec = np.concatenate([vec, np.zeros(d - vec.shape[0], dtype=np.float32)], axis=0)
			elif vec.shape[0] > d:
				vec = vec[:d]
			logger.info("Numpy store query: corpus=%d x %d, vec_dim=%d", self._embeddings.shape[0], self._embeddings.shape[1], vec.shape[0])
			sims = _cosine_sim_matrix(vec, self._embeddings)
			indices = np.argsort(-sims)[:top_k]
			distances = (1.0 - sims[indices]).tolist()
			return {
				"ids": [[self._ids[i] for i in indices]],
				"documents": [[self._documents[i] for i in indices]],
				"metadatas": [[self._metas[i] for i in indices]],
				"distances": [distances],
			}

	def query_by_keywords(self, query: str, top_k: int = 5) -> Dict[str, Any]:
		self._np_load()
		if self._tfidf_vectorizer is None or self._tfidf_matrix is None or self._tfidf_matrix.shape[0] == 0:
			self._rebuild_tfidf()
		if self._tfidf_vectorizer is None or self._tfidf_matrix is None or self._tfidf_matrix.shape[0] == 0:
			return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
		q_vec = self._tfidf_vectorizer.transform([query])
		sims = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
		indices = np.argsort(-sims)[:top_k]
		distances = (1.0 - sims[indices]).tolist()
		return {
			"ids": [[self._ids[i] for i in indices]],
			"documents": [[self._documents[i] for i in indices]],
			"metadatas": [[self._metas[i] for i in indices]],
			"distances": [distances],
		}


