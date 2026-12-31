"""Web search backends: live Tavily, or a recorded cassette for offline runs.

The cassette exists so the evaluation suite can score the same code path without
network access or an API key, and so a run is reproducible.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from app.config.settings import get_settings
from app.tools.errors import ToolError, ToolErrorCode
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class WebBackend(Protocol):
    async def search(self, query: str, max_results: int = 3) -> list[dict[str, Any]]: ...


class TavilyBackend:
    """Live web search."""

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    async def search(self, query: str, max_results: int = 3) -> list[dict[str, Any]]:
        from tavily import AsyncTavilyClient

        client = AsyncTavilyClient(api_key=self._api_key)
        try:
            response = await client.search(query=query, max_results=max_results, search_depth="basic")
        except Exception as exc:  # noqa: BLE001 - provider errors are typed for the model
            text = str(exc)
            code = ToolErrorCode.RATE_LIMITED if "429" in text or "rate" in text.lower() else ToolErrorCode.UPSTREAM_ERROR
            raise ToolError(code, f"Web search provider error: {text[:200]}") from exc

        if not isinstance(response, dict):
            raise ToolError(
                ToolErrorCode.INTERNAL,
                "Web search returned a malformed payload.",
                retryable=False,
            )
        results = response.get("results")
        if results is None or not isinstance(results, list):
            raise ToolError(
                ToolErrorCode.INTERNAL,
                "Web search returned no results field.",
                retryable=False,
            )
        return [
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "snippet": (item.get("content") or "")[:800],
                "score": round(float(item.get("score", 0.0) or 0.0), 4),
            }
            for item in results
            if isinstance(item, dict)
        ]


class CassetteBackend:
    """Replays recorded search results, keyed by normalised query."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._data: dict[str, list[dict[str, Any]]] = {}
        if self._path.exists():
            self._data = json.loads(self._path.read_text())
        else:
            logger.warning("Web cassette not found at %s; every search will be empty.", self._path)

    @staticmethod
    def _key(query: str) -> str:
        return " ".join(query.lower().split())

    async def search(self, query: str, max_results: int = 3) -> list[dict[str, Any]]:
        hits = self._data.get(self._key(query), [])
        return hits[:max_results]


class NullBackend:
    """No provider configured: fail with a code the model can act on."""

    async def search(self, query: str, max_results: int = 3) -> list[dict[str, Any]]:
        raise ToolError(
            ToolErrorCode.UPSTREAM_ERROR,
            "Web search is not configured on this deployment.",
            retryable=False,
        )


_backend: WebBackend | None = None


def get_web_backend() -> WebBackend:
    global _backend
    if _backend is None:
        if settings.WEB_SEARCH_BACKEND == "cassette":
            _backend = CassetteBackend(settings.WEB_SEARCH_CASSETTE)
        elif settings.TAVILY_API_KEY:
            _backend = TavilyBackend(settings.TAVILY_API_KEY)
        else:
            _backend = NullBackend()
    return _backend


def reset_web_backend() -> None:
    """Test hook."""
    global _backend
    _backend = None
