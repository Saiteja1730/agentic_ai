"""Per-request tool context: server-owned state the model never supplies.

`session_id` is the important one. It used to be a tool argument the model had to
invent, which meant a hallucinated session id silently searched the wrong
documents. It lives here instead and is injected at dispatch.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolContext:
    session_id: str = ""
    request_id: str = ""
    records: list[dict[str, Any]] = field(default_factory=list)
    _seen: set[tuple[str, str]] = field(default_factory=set, repr=False)
    _started: float = field(default_factory=time.monotonic, repr=False)
    allowed_tools: tuple[str, ...] = ()
    approvals: tuple[str, ...] = ()
    deadline_s: float | None = None
    max_calls: int = 12
    calls: int = 0

    def reset_clock(self) -> None:
        """Start the wall-clock budget when real work begins, not at construction."""
        self._started = time.monotonic()

    def remaining_budget_s(self) -> float | None:
        if self.deadline_s is None:
            return None
        return max(0.0, self.deadline_s - (time.monotonic() - self._started))

    def budget_exhausted(self) -> bool:
        remaining = self.remaining_budget_s()
        return (remaining is not None and remaining <= 0) or self.calls >= self.max_calls

    def already_called(self, name: str, canonical_args: str) -> bool:
        return (name, canonical_args) in self._seen

    def mark_called(self, name: str, canonical_args: str) -> None:
        self._seen.add((name, canonical_args))

    def record(self, entry: dict[str, Any]) -> None:
        self.calls += 1
        self.records.append(entry)
