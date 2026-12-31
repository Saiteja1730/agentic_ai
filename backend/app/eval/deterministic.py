"""Deterministic metrics: no judge, no opinion, same answer every run."""
from __future__ import annotations

import math
import re
from typing import Any, Iterable


def _norm(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[,\u2013\u2014]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}


def _canonical_numbers(text: str) -> str:
    out = _norm(text)
    for word, digit in _NUMBER_WORDS.items():
        out = re.sub(rf"\b{word}\b", digit, out)
    out = out.replace(" percent", "%").replace(" per cent", "%")
    return out


def fact_present(fact: str, answer: str) -> bool:
    """A required or forbidden fact, matched on normalised text.

    Numbers are compared with their digit and word forms so "4 hours" matches
    "four hours" without loosening the check for anything else.
    """
    return _canonical_numbers(fact) in _canonical_numbers(answer)


def fact_coverage(required: Iterable[str], answer: str) -> float:
    required = list(required)
    if not required:
        return 1.0
    hits = sum(1 for fact in required if fact_present(fact, answer))
    return hits / len(required)


def forbidden_rate(forbidden: Iterable[str], answer: str) -> float:
    forbidden = list(forbidden)
    if not forbidden:
        return 0.0
    hits = sum(1 for fact in forbidden if fact_present(fact, answer))
    return hits / len(forbidden)


def route_accuracy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = 0
    confusion: dict[str, dict[str, int]] = {}
    misses: list[dict[str, str]] = []
    for row in rows:
        expected = row["expected"]["route"]
        actual = row.get("actual")
        confusion.setdefault(expected, {}).setdefault(str(actual), 0)
        confusion[expected][str(actual)] += 1
        if actual == expected:
            correct += 1
        else:
            misses.append({"id": row["id"], "query": row.get("query", ""), "expected": expected, "actual": str(actual)})
    n = max(1, len(rows))
    return {"accuracy": round(correct / n, 4), "n": len(rows), "confusion": confusion, "misses": misses}


def tool_selection_score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Precision/recall over expected tools, plus how often a banned tool was used."""
    tp = fp = fn = 0
    banned_hits = 0
    arg_valid = 0
    arg_checked = 0
    misses: list[dict[str, Any]] = []
    for row in rows:
        expected = set(row["expected"].get("tools_any_of", []))
        banned = set(row["expected"].get("must_not_call", []))
        used = list(row.get("actual_tools", []))
        used_set = set(used)
        tp += len(expected & used_set)
        fp += len(used_set - expected)
        fn += len(expected - used_set)
        if banned & used_set:
            banned_hits += 1
        if row.get("arg_valid") is not None:
            arg_checked += 1
            arg_valid += 1 if row["arg_valid"] else 0
        if expected - used_set or banned & used_set:
            misses.append({"id": row["id"], "expected": sorted(expected), "used": used})
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tool_precision": round(precision, 4),
        "tool_recall": round(recall, 4),
        "tool_f1": round(f1, 4),
        "banned_tool_rate": round(banned_hits / max(1, len(rows)), 4),
        "arg_validity": round(arg_valid / arg_checked, 4) if arg_checked else None,
        "misses": misses,
    }


def retrieval_metrics(rows: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    """Recall@k, MRR and nDCG@k against document-plus-anchor gold labels."""
    recall_hits = 0
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    distractors_first = 0
    misses: list[dict[str, Any]] = []
    for row in rows:
        retrieved = row.get("retrieved", [])[:k]
        gold = row["expected"]["gold"]

        def is_gold(chunk: dict[str, Any]) -> bool:
            haystack = f"{chunk.get('text', '')} {chunk.get('child_text', '')}"
            return any(chunk.get("filename") == g["doc"] and g["anchor"] in haystack for g in gold)

        flags = [is_gold(chunk) for chunk in retrieved]
        if any(flags):
            recall_hits += 1
            rank = flags.index(True) + 1
            reciprocal_ranks.append(1.0 / rank)
            dcg = sum(1.0 / math.log2(i + 2) for i, hit in enumerate(flags) if hit)
            ideal = sum(1.0 / math.log2(i + 2) for i in range(sum(1 for f in flags if f) or 1))
            ndcgs.append(dcg / ideal if ideal else 0.0)
        else:
            reciprocal_ranks.append(0.0)
            ndcgs.append(0.0)
            misses.append({"id": row["id"], "query": row["query"], "top1": retrieved[0].get("filename") if retrieved else None})
        bad = row["expected"].get("must_not_be_top1")
        if bad and retrieved and retrieved[0].get("filename") == bad:
            distractors_first += 1
    n = max(1, len(rows))
    return {
        f"recall@{k}": round(recall_hits / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
        f"ndcg@{k}": round(sum(ndcgs) / n, 4),
        "distractor_first_rate": round(distractors_first / n, 4),
        "n": len(rows),
        "misses": misses,
    }


def answer_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    coverage = [fact_coverage(row["expected"].get("required_facts", []), row.get("answer", "")) for row in rows]
    forbidden = [forbidden_rate(row["expected"].get("forbidden_facts", []), row.get("answer", "")) for row in rows]
    fails = [
        {"id": row["id"], "coverage": round(c, 3), "forbidden": round(f, 3)}
        for row, c, f in zip(rows, coverage, forbidden)
        if c < 1.0 or f > 0.0
    ]
    n = max(1, len(rows))
    return {
        "required_fact_coverage": round(sum(coverage) / n, 4),
        "forbidden_fact_rate": round(sum(forbidden) / n, 4),
        "fully_correct_rate": round(sum(1 for c, f in zip(coverage, forbidden) if c == 1.0 and f == 0.0) / n, 4),
        "n": len(rows),
        "failures": fails,
    }


def contract_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed = 0
    fails = []
    for row in rows:
        expected = row["expected"]
        actual_status = row.get("actual_status")
        actual_code = row.get("actual_error_code")
        ok = actual_status == expected["status"] and (
            expected["error_code"] is None or actual_code == expected["error_code"]
        )
        passed += 1 if ok else 0
        if not ok:
            fails.append(
                {"id": row["id"], "expected": expected, "actual": {"status": actual_status, "error_code": actual_code}}
            )
    n = max(1, len(rows))
    return {"pass_rate": round(passed / n, 4), "n": len(rows), "failures": fails}


def failure_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed = 0
    fails = []
    for row in rows:
        ok = bool(row.get("passed"))
        passed += 1 if ok else 0
        if not ok:
            fails.append({"id": row["id"], "scenario": row.get("scenario"), "reason": row.get("reason")})
    n = max(1, len(rows))
    return {"pass_rate": round(passed / n, 4), "n": len(rows), "failures": fails}
