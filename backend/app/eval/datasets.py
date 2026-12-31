"""Dataset loading and validation for the evaluation suites."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config.settings import get_settings

settings = get_settings()

SUITES = ("routing", "tools", "tool_contracts", "retrieval", "answers", "failure_paths", "guardrails", "filters")


def eval_root() -> Path:
    """Resolve the eval directory whether we run from the repo root or backend/."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "eval"
        if (candidate / "datasets").is_dir():
            return candidate
    return Path("eval")


def load_suite(name: str) -> list[dict[str, Any]]:
    path = eval_root() / "datasets" / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"No dataset for suite '{name}' at {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "id" not in row or "expected" not in row:
                raise ValueError(f"{path}:{line_no} is missing id or expected")
            rows.append(row)
    return rows


def validate_all() -> dict[str, int]:
    """Structural check used by CI: every row has an id, an expectation and a mode."""
    counts: dict[str, int] = {}
    for name in SUITES:
        rows = load_suite(name)
        ids = [row["id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{name}: duplicate ids")
        for row in rows:
            if "requires" not in row:
                raise ValueError(f"{name}/{row['id']}: missing 'requires'")
        counts[name] = len(rows)
    return counts


def fixture_dir() -> Path:
    return eval_root() / "fixtures" / "corpus"


def fixture_documents() -> dict[str, str]:
    return {path.name: path.read_text(encoding="utf-8") for path in sorted(fixture_dir().glob("*.md"))}
