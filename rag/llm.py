from typing import List, Optional, Tuple
import re
import numpy as np
from rag.logger import get_logger
from rag.embeddings import EmbeddingModel

logger = get_logger(__name__)

_GPT4ALL_AVAILABLE = False
_LLAMA_CPP_AVAILABLE = False
try:
	from gpt4all import GPT4All  # type: ignore
	_GPT4ALL_AVAILABLE = True
except Exception:
	pass
try:
	from llama_cpp import Llama  # type: ignore
	_LLAMA_CPP_AVAILABLE = True
except Exception:
	pass


SYSTEM_PROMPT = (
	"You are a helpful assistant. Answer the user's question using ONLY the provided context. "
	"If the answer is not present in the context, say you do not know. "
	"When possible, cite sources using [source: page]. Be concise and factual. "
	"Do not repeat the question text. Avoid repeating the same sentence."
)


def build_prompt_with_citations(question: str, context_blocks: List[str], conversation_history: Optional[List[dict]] = None, require_citations: bool = True, answer_style: str = "concise", target_sentences: Optional[int] = None) -> str:
	history_lines: List[str] = []
	if conversation_history:
		for turn in conversation_history[-5:]:
			history_lines.append(f"User: {turn.get('question','')}")
			history_lines.append(f"Assistant: {turn.get('answer','')}")
	history_text = "\n".join(history_lines)
	context_text = "\n\n---\n\n".join(context_blocks)
	cite_instruction = "Cite sources at the end of sentences like [filename.pdf: page]." if require_citations else "If sources are external, mention site names if known."
	style = (answer_style or "concise").lower()
	if style == "detailed":
		style_instruction = "Write a comprehensive answer (120-300 words). Provide: (1) a clear definition, (2) how it works/mechanism, (3) why it helps/benefits, (4) limitations/trade-offs, and (5) 1 short practical example or numeric comparison. Synthesize across ALL context blocks."
		default_target = 10
	else:
		style_instruction = "Answer in 3-6 sentences focusing on the main points. Synthesize across the provided context."
		default_target = 5
	ts = target_sentences if target_sentences and target_sentences > 0 else default_target
	prompt = (
		f"{SYSTEM_PROMPT}\n\n"
		f"{cite_instruction}\n\n"
		f"{style_instruction}\n"
		f"Target sentences: {ts}\n"
		f"Do not restate the question; answer directly.\n\n"
		f"{'Conversation so far:\n' + history_text + '\n\n' if history_text else ''}"
		f"Context:\n{context_text}\n\n"
		f"Question: {question}\n\n"
		f"Answer:"
	)
	return prompt


class LLMClient:
	def __init__(self, backend: str = "gpt4all", gpt4all_model: str = "Mistral-7B-Instruct.Q4_0.gguf", llama_cpp_model_path: str = "") -> None:
		self.backend = backend
		self.gpt4all_model = gpt4all_model
		self.llama_cpp_model_path = llama_cpp_model_path
		self._gpt4all: Optional["GPT4All"] = None
		self._llama: Optional["Llama"] = None
		self._ensure_backend()

	def _ensure_backend(self) -> None:
		if self.backend == "gpt4all":
			if not _GPT4ALL_AVAILABLE:
				logger.warning("GPT4All not available; falling back to extractive mode")
				self.backend = "extractive"
			else:
				try:
					# Disable downloads to avoid SSL issues in restricted networks.
					# GPT4All will look for the model under %USERPROFILE%/.cache/gpt4all/
					self._gpt4all = GPT4All(self.gpt4all_model, allow_download=False)
					logger.info("Initialized GPT4All with model: %s", self.gpt4all_model)
					return
				except Exception as e:
					logger.warning("Failed to init GPT4All: %s; falling back to extractive mode", str(e))
					self.backend = "extractive"

		if self.backend == "llama.cpp":
			if not _LLAMA_CPP_AVAILABLE:
				logger.warning("llama-cpp-python not available; falling back to extractive mode")
				self.backend = "extractive"
				return
			if not self.llama_cpp_model_path:
				logger.warning("llama.cpp backend selected but no model path provided; falling back to extractive mode")
				self.backend = "extractive"
				return
			try:
				self._llama = Llama(model_path=self.llama_cpp_model_path, n_ctx=4096, verbose=False)
				logger.info("Initialized llama.cpp with model: %s", self.llama_cpp_model_path)
			except Exception as e:
				logger.warning("Failed to init llama.cpp: %s; falling back to extractive mode", str(e))
				self.backend = "extractive"

	def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.2) -> str:
		if self.backend == "gpt4all":
			assert self._gpt4all is not None
			out = self._gpt4all.generate(
				prompt,
				max_tokens=max_tokens,
				temp=temperature,
				top_p=0.9,
				top_k=40,
				repeat_penalty=1.2,
			)
			ctx, q = _parse_prompt_for_context_and_question(prompt)
			return _clean_answer(q, out.strip())
		elif self.backend == "llama.cpp":
			assert self._llama is not None
			resp = self._llama(
				prompt,
				max_tokens=max_tokens,
				temperature=temperature,
				top_p=0.9,
				top_k=40,
				repeat_penalty=1.2,
				stop=["</s>", "User:", "Assistant:"],
			)
			text = resp.get("choices", [{}])[0].get("text", "")
			ctx, q = _parse_prompt_for_context_and_question(prompt)
			return _clean_answer(q, text.strip())
		elif self.backend == "extractive":
			# Heuristic extractive summary: pull the Context block and produce a concise answer.
			context_text, question = _parse_prompt_for_context_and_question(prompt)
			if not context_text:
				return "I don't have enough context to answer."
			# Use simple scoring to select top sentences
			target = _parse_target_sentences(prompt) or 6
			answer = _extractive_answer_from_context(context_text, question, max_sentences=target)
			return _clean_answer(question, answer.strip())
		else:
			logger.error("Unsupported backend: %s; using extractive fallback", self.backend)
			context_text, question = _parse_prompt_for_context_and_question(prompt)
			target = _parse_target_sentences(prompt) or 6
			return _clean_answer(question, _extractive_answer_from_context(context_text, question, max_sentences=target).strip())


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
	if a.ndim == 1:
		a = a.reshape(1, -1)
	if b.ndim == 1:
		b = b.reshape(1, -1)
	na = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
	nb = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
	return float(np.dot(na, nb.T))


def compute_answer_groundedness(answer_text: str, context_blocks: List[str], embedder: EmbeddingModel) -> float:
	"""
	Compute a simple groundedness score by comparing the answer embedding to the centroid of context embeddings.
	Returns cosine similarity in [0, 1]. Higher is better.
	"""
	if not answer_text or not context_blocks:
		return 0.0
	ctx_embs = np.array(embedder.embed_texts(context_blocks), dtype=float)
	ctx_centroid = np.mean(ctx_embs, axis=0)
	ans_emb = np.array(embedder.embed_text(answer_text), dtype=float)
	# cosine similarity (0..1 with normalized embeddings)
	sim = np.dot(ctx_centroid / (np.linalg.norm(ctx_centroid) + 1e-12), ans_emb / (np.linalg.norm(ans_emb) + 1e-12))
	return float(max(0.0, min(1.0, sim)))


def _parse_prompt_for_context_and_question(prompt: str) -> Tuple[str, str]:
	"""
	Extract the Context and Question sections from the prompt assembled by build_prompt_with_citations.
	"""
	context_match = re.search(r"Context:\n(.+?)\n\nQuestion:", prompt, flags=re.DOTALL | re.IGNORECASE)
	question_match = re.search(r"\n\nQuestion:\s*(.+?)\n\nAnswer:", prompt, flags=re.DOTALL | re.IGNORECASE)
	context_text = context_match.group(1).strip() if context_match else ""
	question = question_match.group(1).strip() if question_match else ""
	return context_text, question


def _extractive_answer_from_context(context_text: str, question: str, max_sentences: int = 6) -> str:
	"""
	Very lightweight extractive summary:
	- Split context into sentences
	- Score by simple overlap with question keywords
	- Return top-k sentences in original order
	"""
	# naive sentence split
	sentences = re.split(r"(?<=[.!?])\s+\n?|\n+", context_text)
	sentences = [s.strip() for s in sentences if s and len(s.strip()) > 2]
	if not sentences:
		return "I don't have enough context to answer."
	q_tokens = set(re.findall(r"[A-Za-z0-9]+", question.lower()))
	if not q_tokens:
		q_tokens = set(re.findall(r"[A-Za-z0-9]+", " ".join(sentences[:200]).lower()))
	# score by token overlap
	scored = []
	for idx, s in enumerate(sentences):
		s_tokens = set(re.findall(r"[A-Za-z0-9]+", s.lower()))
		# Skip sentences that are basically the question repeated
		if len(s_tokens) > 0 and (len(q_tokens.intersection(s_tokens)) / max(1, len(s_tokens))) >= 0.7:
			continue
		if question.strip() and question.strip().lower() in s.lower():
			continue
		score = len(q_tokens.intersection(s_tokens))
		scored.append((idx, score))
	# select top sentences
	scored.sort(key=lambda x: (-x[1], x[0]))
	top_indices = sorted([i for i, _ in scored[:max_sentences]])
	selected = [sentences[i] for i in top_indices]
	return " ".join(selected)


def _clean_answer(question: str, text: str) -> str:
	"""
	Remove repeated question echoes and duplicate sentences/lines, including repeated segments separated by dashes.
	"""
	if not text:
		return text
	q_norm = " ".join((question or "").strip().split()).lower()
	# Normalize separators and remove any 'Question:' lines
	text = text.replace("—", "\n").replace("---", "\n").replace(" - ", "\n")
	lines = [ln for ln in text.splitlines() if not ln.strip().lower().startswith("question:")]
	text = "\n".join(lines)
	if q_norm:
		text = re.sub(re.escape(question.strip()), "", text, flags=re.IGNORECASE)
	# Deduplicate sentences while preserving order
	sents = re.split(r"(?<=[.!?])\s+|\n+| • |\u2022", text.strip())
	seen = set()
	cleaned = []
	token_norm_cache = {}
	for s in sents:
		normalized = " ".join(s.strip().split())
		if not normalized:
			continue
		key = normalized.lower()
		if q_norm and q_norm in key:
			continue
		# Exact duplicate
		if key in seen:
			continue
		# Near-duplicate filtering by Jaccard on tokens
		toks = set(re.findall(r"[a-z0-9]+", key))
		is_dup = False
		for prev in list(seen):
			if prev not in token_norm_cache:
				token_norm_cache[prev] = set(re.findall(r"[a-z0-9]+", prev))
			prev_toks = token_norm_cache[prev]
			if toks and prev_toks:
				inter = len(toks & prev_toks)
				union = len(toks | prev_toks)
				if union > 0 and (inter / union) >= 0.9:
					is_dup = True
					break
		if is_dup:
			continue
		seen.add(key)
		cleaned.append(normalized)
	# Limit length to avoid rambling
	if len(cleaned) > 12:
		cleaned = cleaned[:12]
	out = " ".join(cleaned).strip()
	# Final pass: collapse double spaces and trailing separators
	out = re.sub(r"\s{2,}", " ", out)
	out = re.sub(r"(?:-\s*){2,}", "-", out)
	return out


def _parse_target_sentences(prompt: str) -> Optional[int]:
	m = re.search(r"Target sentences:\s*(\d+)", prompt, flags=re.IGNORECASE)
	if not m:
		return None
	try:
		return int(m.group(1))
	except Exception:
		return None


