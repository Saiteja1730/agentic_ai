"""Typed tool errors with a model-facing sentence per code.

Every failure the tool layer can produce maps to exactly one code here, and each
code carries a short instruction the model can act on. That is the difference
between "Web search failed: 502" (which the model ignores) and a result that says
what to do next.
"""
from __future__ import annotations

from enum import Enum
from typing import Any


class ToolErrorCode(str, Enum):
    INVALID_ARGS = "INVALID_ARGS"
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    TIMEOUT = "TIMEOUT"
    RATE_LIMITED = "RATE_LIMITED"
    UPSTREAM_ERROR = "UPSTREAM_ERROR"
    EMPTY_RESULT = "EMPTY_RESULT"
    INTERNAL = "INTERNAL"
    DUPLICATE = "DUPLICATE"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    TOOL_NOT_ALLOWED = "TOOL_NOT_ALLOWED"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"


# Codes the executor may retry. Everything else fails fast: retrying a malformed
# argument or a missing tool only burns the turn budget.
RETRYABLE_CODES = frozenset(
    {ToolErrorCode.TIMEOUT, ToolErrorCode.RATE_LIMITED, ToolErrorCode.UPSTREAM_ERROR}
)

# One actionable sentence per code, written for the model, not for a log reader.
MODEL_HINTS: dict[ToolErrorCode, str] = {
    ToolErrorCode.INVALID_ARGS: "Fix the arguments and call again, or answer without this tool.",
    ToolErrorCode.UNKNOWN_TOOL: "That tool does not exist. Use one of the tools you were given, or answer directly.",
    ToolErrorCode.TIMEOUT: "The tool was too slow. Answer from what you already have instead of retrying.",
    ToolErrorCode.RATE_LIMITED: "The upstream service is rate limiting. Answer from what you already have.",
    ToolErrorCode.UPSTREAM_ERROR: "The upstream service failed. Answer from what you already have.",
    ToolErrorCode.EMPTY_RESULT: "Nothing was found. Use the context you already have and say what is missing.",
    ToolErrorCode.INTERNAL: "The tool returned something unusable. Do not retry it; answer from what you have.",
    ToolErrorCode.DUPLICATE: "You already made this exact call. Use its result instead of repeating it.",
    ToolErrorCode.BUDGET_EXCEEDED: "The tool budget is spent. Answer now with what you have.",
    ToolErrorCode.TOOL_NOT_ALLOWED: "That tool is not available for this request. Answer without it.",
    ToolErrorCode.APPROVAL_REQUIRED: "That tool changes state and needs the user's approval first.",
}


class ToolError(Exception):
    """A tool failure with a stable code, a retryable flag and a model hint."""

    def __init__(
        self,
        code: ToolErrorCode,
        message: str,
        *,
        retryable: bool | None = None,
        hint: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = RETRYABLE_CODES.__contains__(code) if retryable is None else retryable
        self.hint = hint or MODEL_HINTS.get(code, "")
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "error_code": self.code.value,
            "message": self.message,
            "hint": self.hint,
            "retryable": self.retryable,
        }
        if self.details:
            payload["details"] = self.details
        return payload

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.code.value}: {self.message}"
