from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from rag.logger import get_logger

logger = get_logger(__name__)


class EmbeddingModel:
	def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
		self.model_name = model_name
		logger.info("Loading embeddings model: %s", model_name)
		self._model = SentenceTransformer(model_name)

	def embed_texts(self, texts: List[str]) -> List[List[float]]:
		emb = self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
		return emb.tolist() if isinstance(emb, np.ndarray) else emb

	def embed_text(self, text: str) -> List[float]:
		return self.embed_texts([text])[0]


