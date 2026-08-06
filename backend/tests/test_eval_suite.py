"""Automated Test & Evaluation Suite for Agentic AI Research Assistant."""
import asyncio
from app.graph.router import classify_query, RouteType
from app.eval.runner import run_evaluation_suite
from app.rag.chunker import chunk_text_parent_child


def test_parent_child_chunker():
    text = "Saiteja is an AI Engineer specializing in LangGraph. He completed his degree with a 9.2 CGPA."
    items = chunk_text_parent_child(text, parent_chunk_size=120, child_chunk_size=40)
    assert len(items) > 0
    assert items[0].text is not None
    assert items[0].parent_text is not None


async def test_eval_suite_runner():
    summary = await run_evaluation_suite()
    assert summary["sample_count"] > 0
    assert summary["mean_faithfulness"] >= 0.0
    assert summary["mean_context_precision"] >= 0.0
    assert summary["mean_answer_relevance"] >= 0.0


if __name__ == "__main__":
    test_parent_child_chunker()
    asyncio.run(test_eval_suite_runner())
    print("ALL EVALUATION TESTS PASSED SUCCESSFULLY!")
