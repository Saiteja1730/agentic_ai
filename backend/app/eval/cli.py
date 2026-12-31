"""Command line entry point for the evaluation harness.

  python -m app.eval.cli --mode offline
  python -m app.eval.cli --mode live --suite retrieval --suite answers
  python -m app.eval.cli --mode live --gate
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.eval import gate as gate_module
from app.eval.datasets import eval_root
from app.eval.harness import run


def _default_out() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return eval_root() / "results" / f"{stamp}.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the agentic AI evaluation suites")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--suite", action="append", dest="suites", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--gate", action="store_true", help="compare against eval/baseline.json")
    parser.add_argument("--update-baseline", action="store_true", help="record this run as the baseline")
    parser.add_argument("--variant", action="append", dest="variants", default=None,
                        help="run only these retrieval variants (v0_dense, v1_hybrid_rrf, ...)")
    parser.add_argument("--offset", type=int, default=0, help="skip this many rows per suite")
    parser.add_argument("--limit", type=int, default=None, help="only run this many rows per suite")
    parser.add_argument("--judge", action="store_true", help="run LLM judges on the answers suite")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    out_path = args.out or _default_out()
    report = asyncio.run(run(args.mode, args.suites, out_path, variants=args.variants, offset=args.offset, limit=args.limit, judge=args.judge))

    if not args.quiet:
        print(json.dumps({"suites": {k: v.get("metrics") for k, v in report["suites"].items()}}, indent=2, default=str))
        print(f"report: {out_path}")

    baseline_path = eval_root() / "baseline.json"
    if args.update_baseline:
        baseline = gate_module.load_baseline(baseline_path)
        baseline["recorded_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        baseline["last"] = gate_module.flatten(report)
        baseline_path.write_text(json.dumps(baseline, indent=2))
        print(f"baseline updated: {baseline_path}")

    if args.gate:
        ok, problems = gate_module.check(report, gate_module.load_baseline(baseline_path))
        if not ok:
            print("GATE FAILED", json.dumps(problems, indent=2))
            return 1
        print("gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
