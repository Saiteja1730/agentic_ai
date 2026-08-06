"""Batch Evaluation Runner for Agentic AI Assistant.

Runs quantitative benchmark suites against test datasets and logs performance metrics.
"""
import asyncio
from typing import Any
from app.eval.metrics import evaluate_answer_relevance, evaluate_context_precision, evaluate_faithfulness
from app.utils.logger import get_logger
from langsmith import traceable

logger = get_logger(__name__)

# Benchmark evaluation dataset
BENCHMARK_DATASET = [
    {
        "id": "test_1",
        "question": "What is Saiteja CGPA?",
        "context": "Saiteja is an AI Engineer who completed his degree with a CGPA of 9.2 from university.",
        "answer": "Saiteja graduated with a CGPA of 9.2.",
    },
    {
        "id": "test_2",
        "question": "What is the capital of Japan?",
        "context": "Tokyo is the capital city of Japan, known for its technology and culture.",
        "answer": "The capital of Japan is Tokyo.",
    },
]


@traceable(run_type="chain", name="RAGAS_Batch_Benchmark_Run")
async def run_evaluation_suite(dataset: list[dict[str, Any]] = None) -> dict[str, Any]:
    """Run full RAGAS evaluation metrics across the test dataset."""
    eval_dataset = dataset or BENCHMARK_DATASET
    logger.info("[EvalRunner] Running evaluation suite over %d samples...", len(eval_dataset))

    results = []
    total_faithfulness = 0.0
    total_precision = 0.0
    total_relevance = 0.0

    for sample in eval_dataset:
        q = sample["question"]
        ctx = sample.get("context", "")
        ans = sample.get("answer", "")

        faith, prec, rel = await asyncio.gather(
            evaluate_faithfulness(q, ctx, ans),
            evaluate_context_precision(q, ctx),
            evaluate_answer_relevance(q, ans),
        )

        sample_res = {
            "id": sample.get("id"),
            "question": q,
            "faithfulness": faith["score"],
            "context_precision": prec["score"],
            "answer_relevance": rel["score"],
            "reasoning": {
                "faithfulness": faith["reasoning"],
                "precision": prec["reasoning"],
                "relevance": rel["reasoning"],
            },
        }
        results.append(sample_res)

        total_faithfulness += faith["score"]
        total_precision += prec["score"]
        total_relevance += rel["score"]

    n = max(1, len(eval_dataset))
    summary = {
        "sample_count": len(eval_dataset),
        "mean_faithfulness": round(total_faithfulness / n, 3),
        "mean_context_precision": round(total_precision / n, 3),
        "mean_answer_relevance": round(total_relevance / n, 3),
        "details": results,
    }

    logger.info(
        "[EvalRunner Complete] Faithfulness: %.2f | Context Precision: %.2f | Answer Relevance: %.2f",
        summary["mean_faithfulness"],
        summary["mean_context_precision"],
        summary["mean_answer_relevance"],
    )
    return summary
