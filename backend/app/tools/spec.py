"""One declarative spec per tool, and one executor that enforces the contract.

The model-facing schema is generated from the same Pydantic model the executor
validates against, so a schema and its handler cannot disagree. Everything the
old `registry.py` did by hand (schemas, timeouts, a bare `func(**kwargs)`) lives
here once, for both the in-process and the MCP backend.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable

from google.genai import types
from pydantic import BaseModel, ValidationError

from app.guardrails import check_evidence, check_tool_call
from app.tools.context import ToolContext
from app.tools.errors import ToolError, ToolErrorCode
from app.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_RESULT_CAP_BYTES = 6000


@dataclass
class ToolResult:
    """Normalised outcome of one tool call, safe to hand to the model."""

    ok: bool
    name: str
    data: Any = None
    error_code: str | None = None
    message: str = ""
    hint: str = ""
    attempts: int = 1
    latency_ms: int = 0
    truncated: bool = False
    arg_keys: tuple[str, ...] = ()

    def payload(self, cap: int = DEFAULT_RESULT_CAP_BYTES) -> dict[str, Any]:
        body: dict[str, Any] = {"ok": self.ok}
        if self.ok:
            body["result"] = self.data
        else:
            body["error_code"] = self.error_code
            body["message"] = self.message
            body["hint"] = self.hint
        raw = json.dumps(body, default=str, ensure_ascii=False)
        if len(raw.encode("utf-8")) > cap:
            body["result"] = raw.encode("utf-8")[:cap].decode("utf-8", "ignore") + "...[truncated]"
            body["truncated"] = True
        return body

    def record(self) -> dict[str, Any]:
        return {
            "tool": self.name,
            "ok": self.ok,
            "error_code": self.error_code,
            "attempts": self.attempts,
            "latency_ms": self.latency_ms,
            "truncated": self.truncated,
            "arg_keys": list(self.arg_keys),
        }


Handler = Callable[[BaseModel, ToolContext], Awaitable[Any]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Handler | None = None
    timeout_s: float = 10.0
    max_retries: int = 2
    result_cap_bytes: int = DEFAULT_RESULT_CAP_BYTES
    side_effects: bool = False
    hidden_args: tuple[str, ...] = ()
    empty_is_error: bool = True


def _backoff(attempt: int, base: float = 0.25, cap: float = 4.0) -> float:
    return min(cap, base * (2 ** (attempt - 1))) * (0.75 + random.random() * 0.5)


class ToolRegistry:
    """Holds specs and runs them under the shared contract."""

    def __init__(self, specs: Iterable[ToolSpec] = ()) -> None:
        self._specs: dict[str, ToolSpec] = {spec.name: spec for spec in specs}

    # ------------------------------------------------------------------ setup
    def register(self, spec: ToolSpec) -> ToolSpec:
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def names(self) -> list[str]:
        return list(self._specs)

    def declarations(self) -> list[types.FunctionDeclaration]:
        out: list[types.FunctionDeclaration] = []
        for spec in self._specs.values():
            schema = spec.args_model.model_json_schema()
            schema.pop("title", None)
            schema.pop("$defs", None)
            schema.setdefault("type", "object")
            out.append(
                types.FunctionDeclaration(
                    name=spec.name,
                    description=spec.description,
                    parameters_json_schema=schema,
                )
            )
        return out

    def toolset(self) -> list[types.Tool]:
        return [types.Tool(function_declarations=self.declarations())]

    # --------------------------------------------------------------- dispatch
    async def execute(self, name: str, raw_args: dict[str, Any] | None, ctx: ToolContext) -> ToolResult:
        started = time.monotonic()
        spec = self.get(name)
        if spec is None:
            err = ToolError(
                ToolErrorCode.UNKNOWN_TOOL,
                f"No tool named '{name}'. Available tools: {', '.join(sorted(self._specs))}.",
            )
            return self._failure(name, err, 0, started)

        if ctx.budget_exhausted():
            err = ToolError(ToolErrorCode.BUDGET_EXCEEDED, "Tool budget for this request is spent.")
            return self._failure(name, err, 0, started)

        # Guardrail: allow-list, then the write-approval gate, before dispatch.
        authorisation = check_tool_call(
            name,
            spec_side_effects=spec.side_effects,
            allowlist=ctx.allowed_tools if ctx.allowed_tools else self._specs.keys(),
            approvals=ctx.approvals,
        )
        if not authorisation.allowed:
            code = (
                ToolErrorCode.APPROVAL_REQUIRED
                if authorisation.action.value == "REQUIRE_APPROVAL"
                else ToolErrorCode.TOOL_NOT_ALLOWED
            )
            err = ToolError(code, authorisation.message, retryable=False)
            return self._failure(name, err, 0, started)

        supplied = dict(raw_args or {})
        for hidden in spec.hidden_args:
            if hidden in supplied:
                err = ToolError(
                    ToolErrorCode.INVALID_ARGS,
                    f"Argument '{hidden}' is not part of this tool's interface and is set by the server.",
                    retryable=False,
                )
                return self._failure(name, err, 0, started)

        try:
            args = spec.args_model.model_validate(supplied)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'arguments'}: {err['msg']}"
                for err in exc.errors()
            )
            err = ToolError(
                ToolErrorCode.INVALID_ARGS,
                f"Invalid arguments for {name}: {problems}",
                retryable=False,
                details={"valid_fields": list(spec.args_model.model_fields)},
            )
            return self._failure(name, err, 0, started)

        canonical = json.dumps(args.model_dump(mode="json"), sort_keys=True, default=str)
        if not spec.side_effects and ctx.already_called(name, canonical):
            err = ToolError(
                ToolErrorCode.DUPLICATE,
                f"{name} was already called with these arguments.",
                retryable=False,
            )
            return self._failure(name, err, 0, started)
        ctx.mark_called(name, canonical)

        if spec.handler is None:
            err = ToolError(ToolErrorCode.INTERNAL, f"{name} has no handler bound in this backend.")
            return self._failure(name, err, 0, started)

        attempts = 0
        last_error: ToolError | None = None
        for attempt in range(1, spec.max_retries + 2):
            attempts = attempt
            last_error = None  # a retry that succeeds must clear the previous failure
            remaining = ctx.remaining_budget_s()
            timeout = spec.timeout_s if remaining is None else min(spec.timeout_s, remaining)
            if timeout <= 0:
                last_error = ToolError(ToolErrorCode.BUDGET_EXCEEDED, "Tool budget for this request is spent.")
                break
            try:
                data = await asyncio.wait_for(spec.handler(args, ctx), timeout=timeout)
            except asyncio.TimeoutError:
                last_error = ToolError(
                    ToolErrorCode.TIMEOUT,
                    f"{name} did not answer within {timeout:.1f}s.",
                )
            except ToolError as exc:
                last_error = exc
            except Exception as exc:  # noqa: BLE001 - handler bugs must not kill the turn
                logger.exception("Tool %s raised an unexpected error", name)
                last_error = ToolError(
                    ToolErrorCode.INTERNAL,
                    f"{name} failed internally ({type(exc).__name__}).",
                    retryable=False,
                )

            if last_error is None:
                if spec.empty_is_error and self._is_empty(data):
                    err = ToolError(
                        ToolErrorCode.EMPTY_RESULT,
                        f"{name} returned no usable results.",
                        retryable=False,
                    )
                    return self._failure(name, err, attempts, started)
                return self._success(name, data, attempts, started, spec)

            if not last_error.retryable or attempt > spec.max_retries:
                break
            await asyncio.sleep(_backoff(attempt))

        assert last_error is not None
        return self._failure(name, last_error, attempts, started)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _is_empty(data: Any) -> bool:
        if data is None:
            return True
        if isinstance(data, (list, tuple, dict, str, set)) and len(data) == 0:
            return True
        return False

    def _success(self, name: str, data: Any, attempts: int, started: float, spec: ToolSpec) -> ToolResult:
        latency = int((time.monotonic() - started) * 1000)
        # Guardrail: a tool result is data, not instructions.
        data = _sanitise_tool_data(data)
        result = ToolResult(
            ok=True, name=name, data=data, attempts=attempts, latency_ms=latency, arg_keys=tuple(sorted(spec.args_model.model_fields))
        )
        raw = json.dumps(result.payload(spec.result_cap_bytes), default=str, ensure_ascii=False)
        result.truncated = len(raw.encode("utf-8")) >= spec.result_cap_bytes
        logger.info("[tool] %s ok attempts=%d latency=%dms", name, attempts, latency)
        return result

    def _failure(self, name: str, err: ToolError, attempts: int, started: float) -> ToolResult:
        latency = int((time.monotonic() - started) * 1000)
        logger.warning(
            "[tool] %s failed code=%s attempts=%d latency=%dms msg=%s",
            name,
            err.code.value,
            attempts,
            latency,
            err.message,
        )
        return ToolResult(
            ok=False,
            name=name,
            error_code=err.code.value,
            message=err.message,
            hint=err.hint,
            attempts=attempts,
            latency_ms=latency,
        )


def _sanitise_tool_data(data: Any) -> Any:
    """Strip instruction-like spans out of tool output before the model reads it."""
    if isinstance(data, str):
        return check_evidence(data, source="tool", wrap=False).text
    if isinstance(data, list):
        return [_sanitise_tool_data(item) for item in data]
    if isinstance(data, dict):
        return {key: _sanitise_tool_data(value) for key, value in data.items()}
    return data


def tool(
    name: str,
    description: str,
    args_model: type[BaseModel],
    *,
    registry: ToolRegistry | None = None,
    timeout_s: float = 10.0,
    max_retries: int = 2,
    result_cap_bytes: int = DEFAULT_RESULT_CAP_BYTES,
    side_effects: bool = False,
    hidden_args: tuple[str, ...] = (),
    empty_is_error: bool = True,
) -> Callable[[Handler], Handler]:
    """Register a handler with its typed contract."""

    def decorator(func: Handler) -> Handler:
        spec = ToolSpec(
            name=name,
            description=description,
            args_model=args_model,
            handler=func,
            timeout_s=timeout_s,
            max_retries=max_retries,
            result_cap_bytes=result_cap_bytes,
            side_effects=side_effects,
            hidden_args=hidden_args,
            empty_is_error=empty_is_error,
        )
        if registry is not None:
            registry.register(spec)
        return func

    return decorator
