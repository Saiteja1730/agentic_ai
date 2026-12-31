"""Corrective retrieval (CRAG-style).

Retrieve, grade what came back, and act on a bad grade: ask for a better query and
retrieve once more, or say plainly that the documents do not cover it. The point
is that a wrong retrieval stops being silently passed to the writer.
"""
from __future__ import annotations

from typing import Any

from app.config.settings import get_settings
from app.llm.gemini import generate_json

settings = get_settings()
from app.utils.logger import get_logger

logger = get_logger(__name__)

GRADE_SYSTEM = """You grade retrieved passages for a question.
For each passage give a score:
2 = contains the fact needed to answer
1 = related but does not answer it
0 = irrelevant
Respond as JSON: {"scores": [<int>, ...]} with one score per passage, in order."""

REWRITE_SYSTEM = """The retrieval below found nothing useful. Write ONE better search query
for the same question. Use the words the document itself would use.
Respond as JSON: {"query": "..."}"""


async def grade_passages(question: str, passages: list[str]) -> list[int]:
    if not passages:
        return []
    listing = "\n\n".join(f"Passage {i}:\n{text[:900]}" for i, text in enumerate(passages))
    try:
        data = await generate_json(
            f"Question: {question}\n\n{listing}",
            system_instruction=GRADE_SYSTEM,
            temperature=0.0,
            model=settings.GEMINI_FAST_MODEL,
        )
        scores = data.get("scores", []) if isinstance(data, dict) else []
        cleaned = [int(s) for s in scores if isinstance(s, (int, float))]
        if len(cleaned) != len(passages):
            return [1] * len(passages)
        return cleaned
    except Exception as exc:  # noqa: BLE001
        logger.warning("Passage grading failed: %s", exc)
        return [1] * len(passages)


async def propose_better_query(question: str, tried: list[str]) -> str | None:
    try:
        data = await generate_json(
            f"Question: {question}\nQueries already tried: {tried}",
            system_instruction=REWRITE_SYSTEM,
            temperature=0.2,
        )
        query = (data or {}).get("query", "")
        if isinstance(query, str) and query.strip() and query.strip().lower() not in {q.lower() for q in tried}:
            return query.strip()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Corrective query generation failed: %s", exc)
    return None


def apply_grades(chunks: list[dict[str, Any]], scores: list[int]) -> tuple[list[dict[str, Any]], int]:
    graded = []
    for chunk, score in zip(chunks, scores):
        item = dict(chunk)
        item["grade"] = score
        graded.append(item)
    best = max(scores) if scores else 0
    kept = [c for c in graded if c.get("grade", 0) >= 1] or graded
    return kept, best
