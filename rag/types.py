from dataclasses import dataclass
from typing import Dict, Any, Optional, List


@dataclass
class DocumentChunk:
	id: str
	text: str
	source: str
	page: int
	metadata: Dict[str, Any]
	embedding: Optional[List[float]] = None


@dataclass
class RetrievedItem:
	chunk: DocumentChunk
	score: float


