"""Subgraphs for Agentic AI Research Assistant.

Encapsulates Writer and Critic reflection loops into an isolated, reusable StateGraph.
"""
from typing import TypedDict
from langgraph.graph import END, StateGraph

from app.agents.critic import run_critic
from app.agents.writer import run_writer
from app.config.settings import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class SynthesisState(TypedDict):
    question: str
    context: str
    draft: str
    final_answer: str
    critic_score: float
    critic_feedback: str
    iteration: int


async def synthesis_writer_node(state: SynthesisState) -> dict:
    logger.info("[SynthesisSubgraph:Writer] Generating report draft...")
    draft = await run_writer(
        question=state["question"],
        context=state.get("context", ""),
        feedback=state.get("critic_feedback", ""),
    )
    return {"draft": draft, "final_answer": draft}


async def synthesis_critic_node(state: SynthesisState) -> dict:
    logger.info("[SynthesisSubgraph:Critic] Evaluating draft quality...")
    score, feedback = await run_critic(
        question=state["question"],
        context=state.get("context", ""),
        draft=state.get("draft", ""),
    )
    iteration = state.get("iteration", 0) + 1
    return {
        "critic_score": score,
        "critic_feedback": feedback,
        "iteration": iteration,
    }


def route_synthesis(state: SynthesisState) -> str:
    settings = get_settings()
    if settings.MODE == "development":
        return END

    score = state.get("critic_score", 100.0)
    iteration = state.get("iteration", 0)

    if score >= 80.0 or iteration >= 2:
        logger.info("[SynthesisSubgraph] Report approved with score %.1f (iteration %d)", score, iteration)
        return END

    logger.info("[SynthesisSubgraph] Revision required (score %.1f, feedback: %s)", score, state.get("critic_feedback"))
    return "writer"


def build_synthesis_subgraph():
    """Constructs the nested Synthesis & Reflection Subgraph."""
    sg = StateGraph(SynthesisState)
    sg.add_node("writer", synthesis_writer_node)
    sg.add_node("critic", synthesis_critic_node)

    sg.set_entry_point("writer")
    sg.add_edge("writer", "critic")
    sg.add_conditional_edges("critic", route_synthesis, {"writer": "writer", END: END})
    return sg.compile()
