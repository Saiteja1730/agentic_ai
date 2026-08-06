"""Evaluation Metric Suite for Agentic AI Research Assistant.

Calculates RAGAS-style quantitative metrics (Faithfulness, Context Precision,
Context Recall, and Answer Relevance) using LLM-as-a-Judge prompting.
"""
from typing import Any, Dict
from pydantic import BaseModel, Field

from app.llm.gemini import generate_json
from app.utils.logger import get_logger
from langsmith import traceable

logger = get_logger(__name__)


class MetricScore(BaseModel):
    score: float = Field(ge=0.0, le=1.0, description="Normalized score between 0.0 and 1.0")
    reasoning: str = Field(description="Explanation of the assigned score")


FAITHFULNESS_PROMPT = """You are an Expert RAG Evaluation Judge.
Evaluate whether the Claims made in the Generated Answer are strictly supported by the Provided Context.

User Question: {question}
Provided Context: {context}
Generated Answer: {answer}

Calculate Faithfulness:
- Score 1.0 if EVERY claim in the answer is directly grounded in the context.
- Score 0.0 if the answer contains hallucinated facts unmentioned in the context.
- Score proportional to the percentage of grounded claims.

Output MUST be JSON with keys: "score" (float 0.0 to 1.0) and "reasoning" (string)."""


CONTEXT_PRECISION_PROMPT = """You are an Expert Search Retrieval Judge.
Evaluate the Context Precision of the retrieved context chunks for the user question.

User Question: {question}
Retrieved Context Chunks: {context}

Calculate Context Precision:
- Score 1.0 if all retrieved chunks are highly relevant to answering the question.
- Score 0.0 if the chunks are noisy, irrelevant, or off-topic.

Output MUST be JSON with keys: "score" (float 0.0 to 1.0) and "reasoning" (string)."""


ANSWER_RELEVANCE_PROMPT = """You are an AI Output Evaluation Judge.
Evaluate how well the Generated Answer addresses the User Question.

User Question: {question}
Generated Answer: {answer}

Calculate Answer Relevance:
- Score 1.0 if the answer directly, completely, and accurately answers the question.
- Score 0.0 if the answer is evasive, incomplete, or off-topic.

Output MUST be JSON with keys: "score" (float 0.0 to 1.0) and "reasoning" (string)."""


@traceable(run_type="chain", name="RAGAS_Faithfulness_Eval")
async def evaluate_faithfulness(question: str, context: str, answer: str) -> dict[str, Any]:
    """Evaluate whether answer claims are supported by context (Hallucination check)."""
    prompt = FAITHFULNESS_PROMPT.format(question=question, context=context, answer=answer)
    try:
        res = await generate_json(prompt, temperature=0.0)
        return {"score": float(res.get("score", 0.0)), "reasoning": str(res.get("reasoning", ""))}
    except Exception as exc:
        logger.warning("[Eval:Faithfulness] Evaluation failed: %s", exc)
        return {"score": 0.0, "reasoning": f"Eval error: {exc}"}


@traceable(run_type="chain", name="RAGAS_Context_Precision_Eval")
async def evaluate_context_precision(question: str, context: str) -> dict[str, Any]:
    """Evaluate the precision and relevance of retrieved search chunks."""
    prompt = CONTEXT_PRECISION_PROMPT.format(question=question, context=context)
    try:
        res = await generate_json(prompt, temperature=0.0)
        return {"score": float(res.get("score", 0.0)), "reasoning": str(res.get("reasoning", ""))}
    except Exception as exc:
        logger.warning("[Eval:Precision] Evaluation failed: %s", exc)
        return {"score": 0.0, "reasoning": f"Eval error: {exc}"}


@traceable(run_type="chain", name="RAGAS_Answer_Relevance_Eval")
async def evaluate_answer_relevance(question: str, answer: str) -> dict[str, Any]:
    """Evaluate semantic relevance of generated answer to the user question."""
    prompt = ANSWER_RELEVANCE_PROMPT.format(question=question, answer=answer)
    try:
        res = await generate_json(prompt, temperature=0.0)
        return {"score": float(res.get("score", 0.0)), "reasoning": str(res.get("reasoning", ""))}
    except Exception as exc:
        logger.warning("[Eval:Relevance] Evaluation failed: %s", exc)
        return {"score": 0.0, "reasoning": f"Eval error: {exc}"}
