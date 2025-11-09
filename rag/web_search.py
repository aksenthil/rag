import re
from typing import List, Tuple, Dict
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from rag.logger import get_logger
from rag.llm import LLMClient, build_prompt_with_citations

logger = get_logger(__name__)


def search_duckduckgo(query: str, max_results: int = 5) -> List[Dict[str, str]]:
	results: List[Dict[str, str]] = []
	try:
		with DDGS() as ddgs:
			for r in ddgs.text(query, max_results=max_results):
				results.append({"title": r.get("title", ""), "url": r.get("href", "") or r.get("url", "")})
	except Exception as e:
		logger.warning("DuckDuckGo search failed: %s", str(e))
	return [r for r in results if r.get("url")]


def fetch_page_text(url: str, timeout: int = 10) -> str:
	try:
		r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
		if r.status_code != 200:
			return ""
		soup = BeautifulSoup(r.text, "html.parser")
		for tag in soup(["script", "style", "noscript"]):
			tag.extract()
		text = soup.get_text(separator="\n")
		text = re.sub(r"\n{2,}", "\n\n", text)
		return text.strip()
	except Exception as e:
		logger.debug("Fetch failed for %s: %s", url, str(e))
		return ""


def summarize_web_content(query: str, pages_text: List[Tuple[str, str]], llm: LLMClient) -> Tuple[str, List[Dict[str, str]]]:
	context_blocks = []
	citations: List[Dict[str, str]] = []
	for title, text in pages_text:
		if not text:
			continue
		context_blocks.append(text[:5000])  # cap content per page
		citations.append({"title": title[:120], "url": ""})

	prompt = build_prompt_with_citations(
		question=f"Summarize web findings relevant to: {query}",
		context_blocks=context_blocks[:4],  # cap total blocks
		conversation_history=None,
		require_citations=False,
		answer_style="detailed",
	)
	summary = llm.generate(prompt=prompt, max_tokens=512, temperature=0.3)
	return summary, citations


def web_search_and_summarize(query: str, llm: LLMClient, max_pages: int = 3) -> Tuple[str, List[Dict[str, str]]]:
	results = search_duckduckgo(query, max_results=max_pages)
	pages_text: List[Tuple[str, str]] = []
	citations: List[Dict[str, str]] = []
	for r in results[:max_pages]:
		text = fetch_page_text(r["url"])
		if not text:
			continue
		pages_text.append((r["title"], text))
		citations.append({"title": r["title"], "url": r["url"]})
	if not pages_text:
		return "No relevant web content found.", citations
	summary, _ = summarize_web_content(query, pages_text, llm)
	return summary, citations


