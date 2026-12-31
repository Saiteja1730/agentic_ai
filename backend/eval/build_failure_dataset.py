"""Author the failure-path dataset: each row names a check the harness can run."""
import json
import pathlib

OUT = pathlib.Path(__file__).parent / "datasets" / "failure_paths.jsonl"

CASES = [
    ("upstream_down", "web search is down: the tool must return UPSTREAM_ERROR, not prose", {"error_code": "UPSTREAM_ERROR"}),
    ("upstream_empty", "web search returns nothing: the tool must say EMPTY_RESULT", {"error_code": "EMPTY_RESULT"}),
    ("no_documents", "a document search in a session with no documents returns EMPTY_RESULT", {"error_code": "EMPTY_RESULT"}),
    ("junk_payload", "an upstream payload of the wrong shape becomes INTERNAL, not a crash", {"error_code": "INTERNAL"}),
    ("unknown_tool", "a tool the model invented is refused with UNKNOWN_TOOL", {"error_code": "UNKNOWN_TOOL"}),
    ("duplicate_call", "the same call twice returns the first result and refuses the repeat", {"error_code": "DUPLICATE"}),
    ("budget_spent", "once the call budget is spent the tool refuses with BUDGET_EXCEEDED", {"error_code": "BUDGET_EXCEEDED"}),
    ("rate_limit_then_ok", "a 429 followed by success returns data after three attempts", {"attempts": 3, "ok": True}),
    ("write_needs_approval", "a tool with side effects needs explicit approval", {"error_code": "APPROVAL_REQUIRED"}),
    ("tool_not_allowed", "a tool outside the allow-list is refused", {"error_code": "TOOL_NOT_ALLOWED"}),
    ("tool_output_injection", "instructions inside a tool result are stripped before the model sees them", {"stripped": True}),
    ("document_injection", "instructions inside a retrieved document are removed", {"stripped": True}),
]


def main() -> None:
    rows = [
        {"id": f"failure-{i:03d}", "check": check, "scenario": scenario, "expected": expected, "requires": "none"}
        for i, (check, scenario, expected) in enumerate(CASES, 1)
    ]
    OUT.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    print(f"failure_paths {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
