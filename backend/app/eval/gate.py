"""Regression gate: turn a report into a pass/fail against the recorded baseline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def flatten(report: dict[str, Any]) -> dict[str, float]:
    """Pull every numeric metric out of a report into dotted keys."""
    out: dict[str, float] = {}

    def walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in {"rows", "misses", "failures", "confusion", "versions", "settings", "datasets"}:
                    continue
                walk(value, f"{prefix}.{key}" if prefix else str(key))
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            out[prefix] = float(node)

    for suite, payload in (report.get("suites") or {}).items():
        walk(payload.get("metrics", {}), suite)
        for variant, body in (payload.get("variants") or {}).items():
            walk(body.get("metrics", {}), f"{suite}.{variant}")
    return out


def load_baseline(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"floors": {}, "last": {}}
    return json.loads(path.read_text())


def check(report: dict[str, Any], baseline: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """Fail on a metric below its floor, or materially below the last recorded value."""
    values = flatten(report)
    problems: list[dict[str, Any]] = []
    for key, rule in (baseline.get("floors") or {}).items():
        if key not in values:
            continue
        floor = float(rule.get("floor", 0.0))
        if values[key] < floor:
            problems.append({"metric": key, "value": values[key], "floor": floor, "kind": "below_floor"})
    for key, previous in (baseline.get("last") or {}).items():
        if key not in values or not isinstance(previous, (int, float)):
            continue
        tolerance = float((baseline.get("floors", {}).get(key, {}) or {}).get("tolerance", 0.03))
        if values[key] < float(previous) - tolerance:
            problems.append(
                {"metric": key, "value": values[key], "previous": float(previous), "tolerance": tolerance, "kind": "regression"}
            )
    return (not problems), problems
