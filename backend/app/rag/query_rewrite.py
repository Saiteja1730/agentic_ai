"""Query rewriting and decomposition before retrieval.

A user question is often a poor search string. This turns it into one to three
retrieval queries: the original, a keyword form, and separate sub-questions when
the question has more than one part.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from app.config.settings import get_settings
from app.llm.gemini import generate_json

settings = get_settings()
from app.utils.logger import get_logger

logger = get_logger(__name__)

SYSTEM = """You prepare search queries for a document retrieval system.
Rewrite the user's question into up to 3 short retrieval queries.
Rules:
- Keep names, numbers and terms exactly as written.
- Split a multi-part question into one query per part.
- Do not answer the question. Do not add information.
Respond as JSON: {"queries": ["...", "..."]}"""


def _cache_path() -> Path:
    path = Path("eval/cache/rewrites.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _load_cache() -> dict[str, list[str]]:
    path = _cache_path()
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


async def rewrite_query(question: str, max_queries: int = 3) -> list[str]:
    """Return the original question plus rewrites, de-duplicated."""
    question = (question or "").strip()
    if not question:
        return []
    cache = _load_cache()
    key = hashlib.sha1(question.lower().encode("utf-8")).hexdigest()
    if key in cache:
        return cache[key][:max_queries]
    queries = [question]
    try:
        data = await generate_json(
            f"Question: {question}",
            system_instruction=SYSTEM,
            temperature=0.0,
            model=settings.GEMINI_FAST_MODEL,
        )
        for candidate in data.get("queries", []) if isinstance(data, dict) else []:
            if not isinstance(candidate, str):
                continue
            candidate = re.sub(r"\s+", " ", candidate).strip()
            if candidate and candidate.lower() not in {q.lower() for q in queries}:
                queries.append(candidate)
    except Exception as exc:  # noqa: BLE001 - rewriting is an optimisation, never a hard dependency
        logger.warning("Query rewrite failed, using the raw question: %s", exc)
        return queries[:max_queries]
    cache[key] = queries[:max_queries]
    _cache_path().write_text(json.dumps(cache))
    return queries[:max_queries]
