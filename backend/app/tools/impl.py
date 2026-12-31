"""Tool implementations, shared by the in-process backend and the MCP server.

Each function raises `ToolError` with a code the executor understands, and
returns plain data. Formatting for the model happens in one place, not here.
"""
from __future__ import annotations

import ast
import operator
from datetime import datetime, timezone
from typing import Any

from app.config.settings import get_settings
from app.tools.errors import ToolError, ToolErrorCode
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_MAX_EXPRESSION_LEN = 200
_MAX_EXPONENT = 12


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ToolError(ToolErrorCode.INVALID_ARGS, "Only numeric literals are allowed.", retryable=False)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ToolError(ToolErrorCode.INVALID_ARGS, "Exponent is too large.", retryable=False)
        return _ALLOWED_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.operand))
    raise ToolError(
        ToolErrorCode.INVALID_ARGS,
        f"Unsupported syntax in expression: {type(node).__name__}.",
        retryable=False,
    )


async def calculator(expression: str) -> dict[str, Any]:
    """Evaluate a basic arithmetic expression without eval()."""
    expression = (expression or "").strip()
    if not expression:
        raise ToolError(ToolErrorCode.INVALID_ARGS, "Expression is empty.", retryable=False)
    if len(expression) > _MAX_EXPRESSION_LEN:
        raise ToolError(
            ToolErrorCode.INVALID_ARGS,
            f"Expression is longer than {_MAX_EXPRESSION_LEN} characters.",
            retryable=False,
        )
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(
            ToolErrorCode.INVALID_ARGS,
            f"Could not parse the expression: {exc.msg}.",
            retryable=False,
        ) from exc
    try:
        value = _eval_node(tree.body)
    except ZeroDivisionError as exc:
        raise ToolError(ToolErrorCode.INVALID_ARGS, "Division by zero.", retryable=False) from exc
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return {"expression": expression, "value": value}


async def current_date() -> dict[str, Any]:
    """Current UTC date and time, plus the IST wall clock the user reads."""
    now = datetime.now(timezone.utc)
    ist = now.astimezone(timezone.utc).utcoffset()
    return {
        "utc": now.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "iso": now.isoformat(timespec="seconds"),
        "weekday": now.strftime("%A"),
    }


async def web_search(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Search the web through the configured backend (Tavily, or a recorded cassette)."""
    from app.tools.web_backend import get_web_backend

    backend = get_web_backend()
    hits = await backend.search(query, max_results=max_results)
    if not hits:
        raise ToolError(
            ToolErrorCode.EMPTY_RESULT,
            f"No web results for '{query}'.",
            retryable=False,
        )
    return hits


async def pdf_search(query: str, session_id: str, top_k: int = 4) -> list[dict[str, Any]]:
    """Search the documents uploaded in this session."""
    if not session_id:
        raise ToolError(
            ToolErrorCode.INVALID_ARGS,
            "No session is attached to this request, so document search is unavailable.",
            retryable=False,
        )
    from app.rag.retriever import retrieve_relevant_chunks

    chunks = await retrieve_relevant_chunks(session_id, query, top_k=top_k)
    if not chunks:
        raise ToolError(
            ToolErrorCode.EMPTY_RESULT,
            "No matching passages in the documents uploaded in this session.",
            retryable=False,
        )
    return [
        {
            "document": chunk.get("filename", "uploaded document"),
            "passage": (chunk.get("text") or "")[:1200],
            "score": round(float(chunk.get("score", 0.0)), 4),
        }
        for chunk in chunks
    ]
