"""Direct Tavily web search used by the RAG fallback."""

from __future__ import annotations

import json

from langchain_tavily import TavilySearch

from .config import get_api_key
from .logging_config import get_logger

logger = get_logger("search")


class ExternalSearchError(RuntimeError):
    """Raised when external search is unavailable or fails."""


def external_search_available() -> bool:
    """Return whether a Tavily API key is configured."""
    return bool(get_api_key("TAVILY_API_KEY"))


def search_external(query: str, max_results: int = 3) -> str:
    """Search the web directly with Tavily and normalize the result."""
    if not external_search_available():
        raise ExternalSearchError(
            "External search is unavailable. Add TAVILY_API_KEY to your .env "
            "file or Streamlit secrets."
        )

    logger.info("Searching the web for: %s", query[:80])
    try:
        result = TavilySearch(max_results=max_results).invoke({"query": query})
    except Exception as exc:
        logger.exception("Tavily search failed")
        raise ExternalSearchError(f"External search failed: {exc}") from exc

    return _normalize_result(result)


def _normalize_result(result) -> str:
    if isinstance(result, str):
        return result

    if isinstance(result, list):
        blocks: list[str] = []
        for item in result:
            if isinstance(item, dict):
                parts = [
                    str(item[key]).strip()
                    for key in ("title", "url", "content")
                    if item.get(key)
                ]
                blocks.append("\n".join(parts))
            else:
                blocks.append(str(item))
        return "\n\n".join(block for block in blocks if block)

    if isinstance(result, dict):
        return json.dumps(result, indent=2, ensure_ascii=False)

    return str(result)
