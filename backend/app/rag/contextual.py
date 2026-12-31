"""Contextual retrieval: give every chunk a one-line context before embedding.

A child chunk that says "This must be 99.95 percent" is ambiguous on its own.
Prepending a sentence that names the document and section makes both the
embedding and the reranker more accurate. The context is generated once per
unique parent chunk, not per child, because each call costs a model request.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app.llm.gemini import generate_text
from app.utils.logger import get_logger

logger = get_logger(__name__)

SYSTEM = """You write a short context line for a document chunk so it can be found later.
Given the document title and the chunk, reply with ONE sentence (max 25 words) that says
which document and section the chunk belongs to and what it is about. No preamble."""


def _cache_path() -> Path:
    path = Path("eval/cache/contextual.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _load_cache() -> dict[str, str]:
    path = _cache_path()
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def _save_cache(cache: dict[str, str]) -> None:
    _cache_path().write_text(json.dumps(cache, indent=0))


def _key(title: str, text: str) -> str:
    return hashlib.sha1(f"{title}|{text}".encode("utf-8")).hexdigest()


async def context_prefixes(title: str, texts: list[str]) -> list[str]:
    """Return one context line per text, cached by content."""
    cache = _load_cache()
    out: list[str] = []
    changed = False
    for text in texts:
        key = _key(title, text)
        if key not in cache:
            try:
                context = await generate_text(
                    f"Document: {title}\n\nChunk:\n{text[:1200]}",
                    system_instruction=SYSTEM,
                    temperature=0.0,
                    max_output_tokens=80,
                )
                cache[key] = " ".join((context or "").split())[:220]
                changed = True
            except Exception as exc:  # noqa: BLE001
                logger.warning("Contextual chunk generation failed: %s", exc)
                cache[key] = ""
        out.append(cache.get(key, ""))
    if changed:
        _save_cache(cache)
    return out


async def add_context(title: str, chunks: list[str]) -> list[str]:
    """Return chunks with a generated context line prepended."""
    prefixes = await context_prefixes(title, chunks)
    return [f"{prefix}\n{chunk}" if prefix else chunk for prefix, chunk in zip(prefixes, chunks)]
