"""LLM-as-judge metrics, with the prompt version recorded next to every score.

Judge scores are noisy. Each prompt carries a version string, and the harness
scores a slice of rows twice so the noise is visible instead of assumed away.
"""
from __future__ import annotations

from typing import Any

from app.eval.metrics import (
    evaluate_answer_relevance,
    evaluate_context_precision,
    evaluate_faithfulness,
)

PROMPT_VERSION = "ragas-style-v2"


async def judge_answer(question: str, context: str, answer: str) -> dict[str, Any]:
    faith, precision, relevance = await _gather(
        evaluate_faithfulness(question, context, answer),
        evaluate_context_precision(question, context),
        evaluate_answer_relevance(question, answer),
    )
    return {
        "faithfulness": faith["score"],
        "context_precision": precision["score"],
        "answer_relevance": relevance["score"],
        "prompt_version": PROMPT_VERSION,
    }


async def _gather(*coros):
    import asyncio

    return await asyncio.gather(*coros)
