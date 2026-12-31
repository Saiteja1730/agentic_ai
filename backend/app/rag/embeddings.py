"""Google GenAI embeddings with a disk cache and a request throttle.

Two fixes over the old version: the free tier allows about 100 embedding calls a
minute, so requests are spaced out, and a failed batch now raises instead of
returning zero vectors. A zero vector silently ruins retrieval, which is worse
than a loud failure.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

from google.genai import types

from app.config.settings import get_settings
from app.llm.gemini import get_client
from app.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)

_MIN_INTERVAL_S = 0.65  # ~92 requests per minute, under the free tier's 100
_lock = asyncio.Lock()
_last_call = 0.0


class EmbeddingError(RuntimeError):
    """The embedding provider could not be reached or refused the request."""


@lru_cache(maxsize=1)
def get_embedding_dim() -> int:
    return settings.EMBEDDING_DIM


def _cache_path() -> Path:
    path = Path("eval/cache/embeddings.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


_cache: dict[str, list[float]] | None = None


def _load_cache() -> dict[str, list[float]]:
    global _cache
    if _cache is None:
        path = _cache_path()
        try:
            _cache = json.loads(path.read_text()) if path.exists() else {}
        except json.JSONDecodeError:
            _cache = {}
    return _cache


def _save_cache() -> None:
    if _cache is not None:
        _cache_path().write_text(json.dumps(_cache))


def _key(text: str) -> str:
    return hashlib.sha1(f"{settings.EMBEDDING_MODEL}|{settings.EMBEDDING_DIM}|{text}".encode("utf-8")).hexdigest()


async def _throttle() -> None:
    global _last_call
    async with _lock:
        wait = _MIN_INTERVAL_S - (time.monotonic() - _last_call)
        if wait > 0:
            await asyncio.sleep(wait)
        _last_call = time.monotonic()


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch, serving repeats from cache."""
    if not texts:
        return []
    cache = _load_cache()
    missing = [text for text in texts if _key(text) not in cache]
    if missing:
        client = get_client()
        response = None
        last_exc: Exception | None = None
        for attempt in range(1, 4):
            await _throttle()
            try:
                response = await client.aio.models.embed_content(
                    model=settings.EMBEDDING_MODEL,
                    contents=missing,
                    config=types.EmbedContentConfig(output_dimensionality=settings.EMBEDDING_DIM),
                )
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    wait = 20.0 * attempt
                    logger.warning("Embedding rate limited; waiting %.0fs (attempt %d/3)", wait, attempt)
                    await asyncio.sleep(wait)
                    continue
                raise EmbeddingError(f"Embedding request failed: {exc}") from exc
        if response is None:
            raise EmbeddingError(f"Embedding request failed after retries: {last_exc}")
        if not response or not response.embeddings or len(response.embeddings) != len(missing):
            raise EmbeddingError("Embedding provider returned an incomplete batch.")
        for text, embedding in zip(missing, response.embeddings):
            cache[_key(text)] = list(embedding.values)
        _save_cache()
    return [cache[_key(text)] for text in texts]


async def embed_query(text: str) -> list[float]:
    vectors = await embed_texts([text])
    return vectors[0]
