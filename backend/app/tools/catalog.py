"""The tool catalog: argument models, policies and handlers in one place.

This is the single source of truth. The in-process backend and the MCP server
both bind to these specs, and the startup parity check fails loudly if the MCP
server advertises a different tool set.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.tools import impl
from app.tools.context import ToolContext
from app.tools.spec import ToolRegistry, ToolSpec


class CalculatorArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expression: str = Field(
        min_length=1,
        max_length=200,
        description="Arithmetic expression using numbers and + - * / % ** only, e.g. '0.42 * 1000'.",
    )


class WebSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(
        min_length=1,
        max_length=300,
        description="Search query. Keep it short and specific.",
    )
    max_results: int = Field(
        default=3,
        ge=1,
        le=5,
        description="How many results to return (1-5).",
    )


class PdfSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(
        min_length=1,
        max_length=500,
        description="What to look for in the uploaded documents.",
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=10,
        description="How many passages to return (1-10).",
    )


class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


async def _calculator(args: CalculatorArgs, ctx: ToolContext) -> Any:
    return await impl.calculator(args.expression)


async def _current_date(args: EmptyArgs, ctx: ToolContext) -> Any:
    return await impl.current_date()


async def _web_search(args: WebSearchArgs, ctx: ToolContext) -> Any:
    return await impl.web_search(args.query, max_results=args.max_results)


async def _pdf_search(args: PdfSearchArgs, ctx: ToolContext) -> Any:
    return await impl.pdf_search(args.query, ctx.session_id, top_k=args.top_k)


TOOL_SPECS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in [
        ToolSpec(
            name="calculator",
            description=(
                "Evaluate a basic arithmetic expression. Use it for any arithmetic instead of "
                "doing the maths yourself."
            ),
            args_model=CalculatorArgs,
            handler=_calculator,
            timeout_s=2.0,
            max_retries=0,
        ),
        ToolSpec(
            name="current_date",
            description="Get the current date and time. Use it whenever the answer depends on today's date.",
            args_model=EmptyArgs,
            handler=_current_date,
            timeout_s=2.0,
            max_retries=0,
        ),
        ToolSpec(
            name="web_search",
            description=(
                "Search the public web for current information. Use it for news, prices, releases "
                "and anything that changes over time."
            ),
            args_model=WebSearchArgs,
            handler=_web_search,
            timeout_s=12.0,
            max_retries=2,
            result_cap_bytes=6000,
        ),
        ToolSpec(
            name="pdf_search",
            description=(
                "Search the documents uploaded in this session. Use it for anything the user asks "
                "about their own uploaded files."
            ),
            args_model=PdfSearchArgs,
            handler=_pdf_search,
            timeout_s=15.0,
            max_retries=1,
            hidden_args=("session_id",),
            result_cap_bytes=8000,
        ),
    ]
}


def build_local_registry() -> ToolRegistry:
    """Registry whose handlers run in this process."""
    return ToolRegistry(TOOL_SPECS.values())
