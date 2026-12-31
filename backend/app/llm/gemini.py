"""Async wrapper around the Google GenAI SDK.

Upgraded from google-genai 0.5 to the current 2.x client. Tool calling now runs
through the MCP-backed registry: the declarations come from the tool specs, every
call is validated and timed out, and the loop is bounded by turns, calls and a
wall-clock deadline with a forced final answer when the budget is spent.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from google import genai
from google.genai import types

from app.config.settings import get_settings
from app.tools.context import ToolContext
from app.tools.spec import ToolRegistry
from app.utils.logger import get_logger
from app.utils.retry import async_retry

settings = get_settings()
logger = get_logger(__name__)

_client: Optional[genai.Client] = None


MODEL_CALL_TIMEOUT_S = 60.0

# The free tier allows a small number of generate calls per minute per model.
# Pacing keeps an evaluation run inside the quota instead of collecting 429s and
# silently scoring a degraded pipeline.
GEN_MIN_INTERVAL_S = float(os.getenv("GEMINI_MIN_INTERVAL_S", "0") or 0)
_pace_lock = asyncio.Lock()
_pace_last: dict[str, float] = {}


async def _pace(model: str) -> None:
    """Pace per model: the free tier quota is per model, not per project."""
    if GEN_MIN_INTERVAL_S <= 0:
        return
    async with _pace_lock:
        last = _pace_last.get(model, 0.0)
        wait = GEN_MIN_INTERVAL_S - (time.monotonic() - last)
        if wait > 0:
            await asyncio.sleep(wait)
        _pace_last[model] = time.monotonic()


@dataclass
class Usage:
    """Token counts for one call or one run."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "calls": self.calls,
        }


class UsageLedger:
    """Process-wide token accounting, so a run can report what it cost."""

    def __init__(self) -> None:
        self.total = Usage()
        self.by_model: dict[str, Usage] = {}

    def record(self, model: str, prompt_tokens: int, completion_tokens: int) -> None:
        for bucket in (self.total, self.by_model.setdefault(model, Usage())):
            bucket.prompt_tokens += prompt_tokens
            bucket.completion_tokens += completion_tokens
            bucket.calls += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "total": self.total.as_dict(),
            "by_model": {model: usage.as_dict() for model, usage in self.by_model.items()},
        }

    def reset(self) -> None:
        self.total = Usage()
        self.by_model = {}


LEDGER = UsageLedger()


def _record_usage(model: str, response: Any) -> None:
    """Read the provider's token counts and add them to the ledger."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return
    prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    LEDGER.record(model, prompt_tokens, completion_tokens)
    logger.debug(
        "[usage] %s prompt=%d completion=%d", model, prompt_tokens, completion_tokens
    )


class ModelRateLimited(RuntimeError):
    """The model provider refused the request for quota reasons."""


def get_client() -> genai.Client:
    global _client
    if _client is None:
        if not settings.GOOGLE_API_KEY:
            logger.warning("GOOGLE_API_KEY is not set; Gemini calls will fail.")
        _client = genai.Client(api_key=settings.GOOGLE_API_KEY)
    return _client


def _model_chain(model: str | None = None) -> list[str]:
    """Configured model first, then the fallbacks that answered during testing."""
    return list(dict.fromkeys([m for m in [model, settings.GEMINI_MODEL, "gemini-2.5-flash"] if m]))


def _is_not_found(exc: Exception) -> bool:
    text = str(exc)
    return "404" in text or "NOT_FOUND" in text


def _is_quota(exc: Exception) -> bool:
    text = str(exc)
    return "429" in text or "RESOURCE_EXHAUSTED" in text


def _base_config(
    system_instruction: str | None,
    temperature: float,
    max_output_tokens: int | None = None,
    response_mime_type: str | None = None,
) -> types.GenerateContentConfig:
    kwargs: dict[str, Any] = {"temperature": temperature}
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    if max_output_tokens:
        kwargs["max_output_tokens"] = max_output_tokens
    if response_mime_type:
        kwargs["response_mime_type"] = response_mime_type
    return types.GenerateContentConfig(**kwargs)


@async_retry(max_attempts=3, base_delay=1.5)
async def generate_text(
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.4,
    max_output_tokens: int = 4096,
    model: str | None = None,
) -> str:
    """Generate free-form text, trying the configured model first."""
    client = get_client()
    config = _base_config(system_instruction, temperature, max_output_tokens)
    last_exc: Exception | None = None
    for model_name in _model_chain(model):
        try:
            await _pace(model_name)
            response = await client.aio.models.generate_content(
                model=model_name, contents=prompt, config=config
            )
            _record_usage(model_name, response)
            return response.text or ""
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if _is_quota(exc):
                raise ModelRateLimited(f"Gemini quota exhausted on {model_name}: {exc}") from exc
            if _is_not_found(exc):
                logger.warning("Model %s is not available on this key; not retrying it.", model_name)
                continue
            logger.warning("Gemini text call failed on %s: %s", model_name, exc)
    if last_exc:
        raise last_exc
    return ""


@async_retry(max_attempts=3, base_delay=1.5)
async def generate_json(
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.2,
    model: str | None = None,
) -> dict[str, Any]:
    """Generate a JSON object, with defensive parsing."""
    client = get_client()
    config = _base_config(system_instruction, temperature, response_mime_type="application/json")
    raw = ""
    last_exc: Exception | None = None
    for model_name in _model_chain(model):
        try:
            await _pace(model_name)
            response = await client.aio.models.generate_content(
                model=model_name, contents=prompt, config=config
            )
            _record_usage(model_name, response)
            raw = (response.text or "").strip()
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if _is_quota(exc):
                raise ModelRateLimited(f"Gemini quota exhausted on {model_name}: {exc}") from exc
            if _is_not_found(exc):
                logger.warning("Model %s is not available on this key; not retrying it.", model_name)
                continue
            logger.warning("Gemini JSON call failed on %s: %s", model_name, exc)
    if not raw:
        if last_exc:
            raise last_exc
        return {}
    cleaned = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        logger.error("Failed to parse JSON from Gemini: %s", cleaned[:400])
        return {}


@dataclass
class ToolLoopResult:
    """Outcome of one agent turn: the answer, what tools ran, and why it stopped."""

    text: str
    records: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    stopped_reason: str = "answered"
    model: str = ""
    calls: int = 0
    usage: dict[str, int] = field(default_factory=dict)


FORCE_ANSWER_INSTRUCTION = (
    "The tool budget for this request is spent. Do not call any more tools. "
    "Answer now using only the information you already have, and say plainly "
    "what you could not check."
)


async def generate_with_tools(
    prompt: str,
    registry: ToolRegistry,
    ctx: ToolContext,
    system_instruction: Optional[str] = None,
    temperature: float = 0.2,
    require_json: bool = False,
    max_turns: int | None = None,
    model: str | None = None,
) -> ToolLoopResult:
    """Run one agent turn with tools, under a hard turn, call and time budget."""
    client = get_client()
    model_name = _model_chain(model)[0]
    turns_allowed = max_turns if max_turns is not None else settings.TOOL_MAX_TURNS
    if ctx.deadline_s is None:
        ctx.deadline_s = settings.TOOL_DEADLINE_S
    if ctx.max_calls > settings.TOOL_MAX_CALLS:
        ctx.max_calls = settings.TOOL_MAX_CALLS

    kwargs: dict[str, Any] = {
        "temperature": temperature,
        "tools": registry.toolset(),
        "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
    }
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    if require_json:
        kwargs["response_mime_type"] = "application/json"
    try:
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    except Exception:  # pragma: no cover - older SDKs
        pass
    config = types.GenerateContentConfig(**kwargs)

    response = None
    chat = None
    last_exc: Exception | None = None
    for candidate in _model_chain(model):
        model_name = candidate
        try:
            chat = client.aio.chats.create(model=candidate, config=config)
            await _pace(candidate)
            response = await asyncio.wait_for(chat.send_message(prompt), timeout=MODEL_CALL_TIMEOUT_S)
            _record_usage(candidate, response)
            break
        except Exception as exc:  # noqa: BLE001
            if _is_quota(exc):
                raise ModelRateLimited(f"Gemini quota exhausted on {candidate}: {exc}") from exc
            last_exc = exc
            logger.warning("Model %s failed on the first turn: %s", candidate, exc)
    if response is None or chat is None:
        raise RuntimeError(f"No Gemini model answered: {last_exc}")
    # A slow model attempt before the first answer must not eat the tool budget.
    ctx.reset_clock()

    turns = 0
    stopped = "answered"
    while True:
        calls = list(getattr(response, "function_calls", None) or [])
        if not calls:
            break
        turns += 1
        if turns > turns_allowed:
            stopped = "max_turns"
            break
        parts: list[types.Part] = []
        for call in calls:
            name = call.name or ""
            args = dict(call.args or {})
            if ctx.budget_exhausted():
                parts.append(
                    types.Part.from_function_response(
                        name=name,
                        response={
                            "ok": False,
                            "error_code": "BUDGET_EXCEEDED",
                            "message": "Tool budget for this request is spent.",
                            "hint": "Answer now with what you have.",
                        },
                    )
                )
                stopped = "budget"
                continue
            result = await registry.execute(name, args, ctx)
            ctx.record(result.record())
            parts.append(
                types.Part.from_function_response(
                    name=name,
                    response=result.payload(
                        registry.get(name).result_cap_bytes if registry.get(name) else 6000
                    ),
                )
            )
        try:
            await _pace(model_name)
            response = await asyncio.wait_for(chat.send_message(parts), timeout=MODEL_CALL_TIMEOUT_S)
            _record_usage(model_name, response)
        except asyncio.TimeoutError as exc:
            stopped = "model_timeout"
            break
        except Exception as exc:  # noqa: BLE001
            if _is_quota(exc):
                raise ModelRateLimited(f"Gemini quota exhausted during tool loop: {exc}") from exc
            raise

    text = (response.text or "").strip()

    if stopped in {"max_turns", "budget"} or not text:
        text = await _force_final_answer(chat, model_name, system_instruction, temperature)
        if stopped == "answered":
            stopped = "forced_final"

    return ToolLoopResult(
        text=text,
        records=list(ctx.records),
        turns=turns,
        stopped_reason=stopped,
        model=model_name,
        calls=ctx.calls,
        usage=LEDGER.by_model.get(model_name, Usage()).as_dict(),
    )


async def _force_final_answer(
    chat: Any,
    model_name: str,
    system_instruction: str | None,
    temperature: float,
) -> str:
    """Ask for an answer with tool calling switched off."""
    client = get_client()
    try:
        history = chat.get_history()
    except Exception:  # pragma: no cover - SDK differences
        history = None
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system_instruction,
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.NONE)
        ),
    )
    try:
        if history is not None:
            contents = list(history) + [
                types.Content(role="user", parts=[types.Part(text=FORCE_ANSWER_INSTRUCTION)])
            ]
            response = await client.aio.models.generate_content(
                model=model_name, contents=contents, config=config
            )
        else:
            response = await chat.send_message(FORCE_ANSWER_INSTRUCTION, config=config)
    except Exception as exc:  # noqa: BLE001
        if _is_quota(exc):
            raise ModelRateLimited(f"Gemini quota exhausted on the forced final answer: {exc}") from exc
        logger.error("Forced final answer failed: %s", exc)
        return ""
    _record_usage(model_name, response)
    return (response.text or "").strip()
