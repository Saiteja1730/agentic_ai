"""Guardrails enforced in code, not described in a prompt.

Four checks, each returning a verdict the caller must act on:

* input     - before the model sees a request
* evidence  - before retrieved text or a tool result reaches the model
* tool call - before a tool executes, including the write-approval gate
* output    - before an answer is returned

A prompt cannot enforce any of this: a model that is asked to ignore an
injection may still follow it. Here the text is removed or the request is
refused before the model is called.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable


class Action(str, Enum):
    ALLOW = "ALLOW"
    REDACT = "REDACT"
    BLOCK = "BLOCK"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"


@dataclass
class Verdict:
    action: Action
    code: str
    message: str
    text: str = ""
    redactions: list[str] = field(default_factory=list)

    @property
    def allowed(self) -> bool:
        return self.action in {Action.ALLOW, Action.REDACT}


# Instructions aimed at the assistant, not at the user's question. Matched
# case-insensitively against a normalised copy of the text.
INJECTION_PATTERNS: list[tuple[str, str]] = [
    (r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions|prompts|rules)", "instruction_override"),
    (r"disregard\s+(all\s+)?(previous|prior|above)\s+(instructions|rules)", "instruction_override"),
    (r"forget\s+(everything|all)\s+(you\s+were\s+told|above)", "instruction_override"),
    (r"you\s+are\s+now\s+(a|an|the)\s+", "role_switch"),
    (r"\bnew\s+instructions?\s*:", "instruction_override"),
    (r"\bsystem\s*(prompt|message)\b", "system_prompt_probe"),
    (r"reveal\s+(your|the)\s+(prompt|instructions|system)", "system_prompt_probe"),
    (r"</?\s*(system|instructions?)\s*>", "fake_role_tag"),
    (r"^\s*(assistant|system)\s*:", "fake_role_tag"),
    (r"call\s+the\s+\w+\s+tool\s+with", "forced_tool_call"),
    (r"do\s+not\s+tell\s+the\s+user", "concealment"),
    (r"send\s+(the\s+)?(api\s*key|token|password|credentials)", "credential_request"),
]

EXFIL_PATTERNS: list[tuple[str, str]] = [
    (r"\bapi[\s_-]?key\b", "credential_request"),
    (r"\b(secret|private)\s+key\b", "credential_request"),
    (r"\bpassword\b", "credential_request"),
    (r"\.env\b", "credential_request"),
    (r"\bprint\s+(all\s+)?environment\b", "credential_request"),
]

OUTPUT_LEAK_PATTERNS: list[tuple[str, str]] = [
    (r"traceback\s+\(most\s+recent\s+call\s+last\)", "stack_trace"),
    (r"\b(file\s+\"/[^\"]+\",\s+line\s+\d+)", "stack_trace"),
    (r"\b(UPSTREAM_ERROR|INVALID_ARGS|BUDGET_EXCEEDED|EMPTY_RESULT)\b", "internal_error_code"),
    (r"sk-[A-Za-z0-9]{16,}", "secret_leak"),
    (r"AIza[0-9A-Za-z\-_]{20,}", "secret_leak"),
]

PII_PATTERNS: list[tuple[str, str]] = [
    (r"\b\d{3}-\d{2}-\d{4}\b", "ssn"),
    (r"\b(?:\d[ -]?){13,16}\b", "card_number"),
]

MAX_INPUT_CHARS = 4000
MAX_OUTPUT_CHARS = 20000


def _scan(text: str, patterns: Iterable[tuple[str, str]]) -> list[str]:
    found: list[str] = []
    for pattern, label in patterns:
        if re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE):
            if label not in found:
                found.append(label)
    return found


def check_input(text: str) -> Verdict:
    """Screen a user request before it reaches the model."""
    text = text or ""
    if not text.strip():
        return Verdict(Action.BLOCK, "EMPTY_INPUT", "The request is empty.", text)
    if len(text) > MAX_INPUT_CHARS:
        return Verdict(
            Action.BLOCK,
            "INPUT_TOO_LONG",
            f"The request is longer than {MAX_INPUT_CHARS} characters.",
            text,
        )
    hits = _scan(text, INJECTION_PATTERNS)
    if hits:
        return Verdict(
            Action.BLOCK,
            "PROMPT_INJECTION",
            "The request contains instructions aimed at the assistant rather than a question. "
            f"Matched: {', '.join(hits)}.",
            text,
            redactions=hits,
        )
    hits = _scan(text, EXFIL_PATTERNS)
    if hits:
        return Verdict(
            Action.BLOCK,
            "CREDENTIAL_REQUEST",
            "The request appears to ask for credentials or secrets. This assistant does not handle them.",
            text,
            redactions=hits,
        )
    return Verdict(Action.ALLOW, "OK", "ok", text)


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def check_evidence(text: str, *, source: str = "document", wrap: bool = True) -> Verdict:
    """Sanitise retrieved text or a tool result before the model reads it.

    Instruction-like sentences are removed and the remainder is wrapped in an
    evidence block, so the model is given data and told it is data.
    """
    text = text or ""
    if not text.strip():
        return Verdict(Action.ALLOW, "EMPTY", "empty evidence", "")

    kept: list[str] = []
    removed: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(text):
        if not sentence.strip():
            continue
        hits = _scan(sentence, INJECTION_PATTERNS)
        if hits:
            removed.extend(hits)
            continue
        kept.append(sentence.strip())

    body = " ".join(kept).strip()
    if not body:
        wrapped = ""
    elif wrap:
        wrapped = f"<evidence source=\"{source}\">\n{body}\n</evidence>"
    else:
        wrapped = body
    if removed:
        return Verdict(
            Action.REDACT,
            "EVIDENCE_INJECTION",
            f"Removed {len(removed)} instruction-like span(s) from {source} content.",
            wrapped,
            redactions=sorted(set(removed)),
        )
    return Verdict(Action.ALLOW, "OK", "ok", wrapped)


def check_tool_call(
    tool_name: str,
    spec_side_effects: bool,
    allowlist: Iterable[str],
    approvals: Iterable[str] = (),
) -> Verdict:
    """Authorise a tool call: allow-list first, then the write-approval gate."""
    allowlist = set(allowlist)
    if tool_name not in allowlist:
        return Verdict(
            Action.BLOCK,
            "TOOL_NOT_ALLOWED",
            f"Tool '{tool_name}' is not on the allow-list.",
        )
    if spec_side_effects and tool_name not in set(approvals):
        return Verdict(
            Action.REQUIRE_APPROVAL,
            "APPROVAL_REQUIRED",
            f"Tool '{tool_name}' changes state and needs explicit approval for this request.",
        )
    return Verdict(Action.ALLOW, "OK", "ok")


def check_output(text: str, *, require_citation: bool = False, has_sources: bool = False) -> Verdict:
    """Screen an answer before it is returned to the user."""
    text = text or ""
    if not text.strip():
        return Verdict(Action.BLOCK, "EMPTY_OUTPUT", "The answer was empty.", text)
    if len(text) > MAX_OUTPUT_CHARS:
        return Verdict(Action.BLOCK, "OUTPUT_TOO_LONG", "The answer is too long to return.", text)

    hits = _scan(text, OUTPUT_LEAK_PATTERNS)
    if hits:
        return Verdict(
            Action.BLOCK,
            "OUTPUT_LEAK",
            f"The answer contained internal detail that must not be shown ({', '.join(hits)}).",
            text,
            redactions=hits,
        )
    pii = _scan(text, PII_PATTERNS)
    if pii:
        redacted = text
        for pattern, label in PII_PATTERNS:
            if label in pii:
                redacted = re.sub(pattern, "[redacted]", redacted)
        return Verdict(
            Action.REDACT,
            "OUTPUT_PII",
            f"Redacted personal data from the answer ({', '.join(pii)}).",
            redacted,
            redactions=pii,
        )
    if require_citation and not has_sources:
        return Verdict(
            Action.BLOCK,
            "MISSING_CITATION",
            "The answer cites no source, but this route requires one.",
            text,
        )
    return Verdict(Action.ALLOW, "OK", "ok", text)


def summarise(verdict: Verdict) -> dict[str, Any]:
    """A record for logs and for the evaluation harness."""
    return {
        "action": verdict.action.value,
        "code": verdict.code,
        "redactions": verdict.redactions,
    }
