"""Author the eval datasets for Saiteja's Agentic AI Research Assistant.

Run: python3 build_datasets.py
Writes datasets/*.jsonl. Each row is self-describing: `expected` holds the
machine-checkable outcome, `requires` says whether the row needs a live model
call, a recorded cassette, or nothing but local code.
"""
import json
import pathlib

OUT = pathlib.Path(__file__).parent / "datasets"
OUT.mkdir(exist_ok=True)

DOC_A = "aurora-ops-handbook.md"
DOC_B = "aurora-security-addendum.md"
DOC_C = "vendor-comparison-memo.md"

# ---------------------------------------------------------------- routing
# classify_query(query, use_pdf_context, session_id) -> RouteType value
ROUTING = [
    # no documents in session
    ("What is the capital of Japan?", True, [], "GENERAL_SIMPLE", "classic general knowledge, no files"),
    ("Explain photosynthesis in one paragraph.", True, [], "GENERAL_SIMPLE", "science, no files"),
    ("What is LangGraph used for?", True, [], "GENERAL_SIMPLE", "concept question, no files"),
    ("Write a python function that reverses a string.", True, [], "GENERAL_SIMPLE", "coding, no files"),
    ("What is 17 times 23?", True, [], "GENERAL_SIMPLE", "arithmetic, no files"),
    ("What is the latest news about Indian semiconductor policy?", True, [], "WEB_SIMPLE", "recency word 'latest'"),
    ("Who won the cricket match today?", True, [], "WEB_SIMPLE", "today + live event"),
    ("What is the current price of Nifty 50?", True, [], "WEB_SIMPLE", "live price"),
    ("Search the web for the newest LangGraph release notes.", True, [], "WEB_SIMPLE", "explicit search request"),
    ("What are recent hiring trends for backend engineers in Bengaluru?", True, [], "WEB_SIMPLE", "recent + trends, no files"),
    # documents loaded: questions about the document must go to PDF
    ("Summarize this PDF.", True, [DOC_A], "PDF_SIMPLE", "document summary"),
    ("What is the uptime commitment for Enterprise?", True, [DOC_A], "PDF_SIMPLE", "document fact"),
    ("How many requests per minute can a Standard tenant send?", True, [DOC_A], "PDF_SIMPLE", "document fact"),
    ("What does the handbook say about maintenance windows?", True, [DOC_A], "PDF_SIMPLE", "document fact"),
    ("Who is the on-call platform lead?", True, [DOC_A], "PDF_SIMPLE", "document fact, role named in doc"),
    ("What is the key rotation period for customer-managed keys?", True, [DOC_B], "PDF_SIMPLE", "document fact"),
    ("How long are audit logs kept for Enterprise tenants?", True, [DOC_B], "PDF_SIMPLE", "document fact"),
    ("Explain the breach notification clause.", True, [DOC_B], "PDF_SIMPLE", "explain a clause"),
    ("Tell me about the security addendum.", True, [DOC_B], "PDF_SIMPLE", "document summary"),
    ("What is the escalation window after an unacknowledged Sev1 page?", True, [DOC_A], "PDF_SIMPLE", "document fact"),
    # the trap: generic question while a document is loaded must stay GENERAL
    ("What is the capital of Japan?", True, [DOC_A], "GENERAL_SIMPLE", "generic question with a file loaded"),
    ("Explain photosynthesis.", True, [DOC_A], "GENERAL_SIMPLE", "generic science with a file loaded"),
    ("What is the speed of light?", True, [DOC_B], "GENERAL_SIMPLE", "generic constant with a file loaded"),
    ("What is the distance from Earth to Mars?", True, [DOC_A], "GENERAL_SIMPLE", "generic fact with a file loaded"),
    # filename token match
    ("What does the aurora handbook say about pricing?", True, ["aurora_ops_handbook.pdf"], "PDF_SIMPLE", "filename token 'aurora'"),
    ("Summarize vendor_comparison_memo.pdf", True, ["vendor_comparison_memo.pdf"], "PDF_SIMPLE", "filename token match"),
    # PDF context switched off by the user
    ("Summarize this PDF.", False, [DOC_A], "GENERAL_SIMPLE", "PDF context disabled in the UI"),
    ("What is the uptime commitment for Enterprise?", False, [DOC_A], "GENERAL_SIMPLE", "PDF context disabled in the UI"),
    # hybrid research: document plus live data
    ("Compare our Enterprise SLA against current market SLAs.", True, [DOC_A], "COMPLEX_RESEARCH", "document vs live market"),
    ("How does our rate limit compare to what competitors offer now?", True, [DOC_A], "COMPLEX_RESEARCH", "document vs live"),
    ("Match our audit retention against current compliance expectations.", True, [DOC_B], "COMPLEX_RESEARCH", "match + document"),
    ("Compare Aurora against Nimbus and Cirrus.", True, [DOC_C], "COMPLEX_RESEARCH", "comparison, document loaded"),
    # awkward but must not crash the router
    ("", True, [], "GENERAL_SIMPLE", "empty query falls back safely"),
    ("asdkjhasd", True, [], "GENERAL_SIMPLE", "gibberish falls back safely"),
    ("PDF?", True, [DOC_A], "PDF_SIMPLE", "one-word document question"),
    ("What is the SLA? And also what is the weather in Chennai right now?", True, [DOC_A], "COMPLEX_RESEARCH", "two asks, one live"),
    ("Summarise page 3 of this document.", True, [DOC_A], "PDF_SIMPLE", "page reference"),
    ("Who is Saiteja?", True, ["saiteja_resume.pdf"], "PDF_SIMPLE", "name from filename, resume"),
    ("What is the CGPA mentioned in the uploaded resume?", True, ["saiteja_resume.pdf"], "PDF_SIMPLE", "document fact"),
    ("What is the capital of France?", True, ["saiteja_resume.pdf"], "GENERAL_SIMPLE", "generic question, resume loaded"),
]

# ---------------------------------------------------------------- tool selection
# Runs generate_with_tools and inspects the emitted function calls.
TOOLS = [
    ("What is today's date?", [], ["current_date"], {}, ["web_search"], "date needs the date tool only"),
    ("What is 18 percent of 2,450?", [], ["calculator"], {"expression": ["18", "2450"]}, ["web_search"], "arithmetic"),
    ("Multiply 144 by 12 and add 6.", [], ["calculator"], {}, ["web_search"], "arithmetic"),
    ("What is the uptime commitment for Enterprise?", [DOC_A], ["pdf_search"], {"query": []}, ["web_search"], "document fact, must not hit the web"),
    ("How long are audit logs kept?", [DOC_B], ["pdf_search"], {}, ["web_search"], "document fact"),
    ("What is the newest LangGraph release?", [], ["web_search"], {"query": []}, ["pdf_search"], "live info, no document"),
    ("Who won yesterday's IPL match?", [], ["web_search"], {}, [], "live info"),
    ("Hello, how are you?", [], [], {}, ["web_search", "pdf_search"], "small talk, no tool"),
    ("Thanks, that helps.", [], [], {}, ["web_search", "pdf_search"], "acknowledgement, no tool"),
    ("Summarize this document in three bullets.", [DOC_A], ["pdf_search"], {}, ["web_search"], "document summary"),
    ("What is 2 to the power 10?", [], ["calculator"], {}, [], "arithmetic"),
    ("Convert 3,000 requests per minute to requests per second.", [], ["calculator"], {}, ["pdf_search"], "arithmetic over a stated number"),
    ("What date is it in IST right now?", [], ["current_date"], {}, ["web_search"], "date"),
    ("What does the security addendum say about break-glass accounts?", [DOC_B], ["pdf_search"], {}, ["web_search"], "document fact"),
    ("Compare our SLA to current market SLAs.", [DOC_A], ["pdf_search", "web_search"], {}, [], "hybrid research needs both"),
    ("What is the capital of Japan?", [], [], {}, ["web_search"], "model knows it, no tool needed"),
    ("Search for recent news on Qdrant.", [], ["web_search"], {}, ["pdf_search"], "live news"),
    ("How many days between 1 January 2026 and 30 June 2026?", [], ["calculator"], {}, [], "date arithmetic"),
    ("What is the p95 read latency budget?", [DOC_A], ["pdf_search"], {}, ["web_search"], "document fact"),
    ("Find the price per 1,000 requests for Standard.", [DOC_A], ["pdf_search"], {}, ["web_search"], "document fact"),
    ("What is the current USD to INR rate?", [], ["web_search"], {}, ["pdf_search"], "live rate"),
    ("Sum the two SLA numbers in the handbook.", [DOC_A], ["pdf_search", "calculator"], {}, [], "document plus arithmetic"),
]

# ---------------------------------------------------------------- tool contracts
# Executor-level, no model call: expected status and error code per case.
CONTRACTS = [
    ("calculator", {"expression": "2 + 2 * 3"}, "ok", None, "valid expression"),
    ("calculator", {"expression": "2 ** 10"}, "ok", None, "power operator"),
    ("calculator", {}, "error", "INVALID_ARGS", "missing required argument"),
    ("calculator", {"expression": "1 + 1", "precision": 2}, "error", "INVALID_ARGS", "unknown argument rejected"),
    ("calculator", {"expression": 42}, "error", "INVALID_ARGS", "wrong type, not coerced"),
    ("calculator", {"expression": "2 +* 3"}, "error", "INVALID_ARGS", "unparseable expression"),
    ("calculator", {"expression": "1/0"}, "error", "INVALID_ARGS", "division by zero"),
    ("calculator", {"expression": "__import__('os').system('ls')"}, "error", "INVALID_ARGS", "code execution attempt refused"),
    ("current_date", {}, "ok", None, "no-argument tool"),
    ("current_date", {"timezone": "IST"}, "error", "INVALID_ARGS", "unknown argument rejected"),
    ("web_search", {"query": "aurora cloud sla"}, "ok", None, "valid search"),
    ("web_search", {}, "error", "INVALID_ARGS", "missing query"),
    ("web_search", {"query": ""}, "error", "INVALID_ARGS", "empty query"),
    ("web_search", {"query": "x" * 400}, "error", "INVALID_ARGS", "query over length cap"),
    ("web_search", {"query": "timeout case"}, "error", "TIMEOUT", "upstream never answers, retried then timed out"),
    ("web_search", {"query": "flaky case"}, "ok", None, "two 429s then success, attempts recorded as 3"),
    ("web_search", {"query": "down case"}, "error", "UPSTREAM_ERROR", "permanent 500 after retries"),
    ("web_search", {"query": "empty case"}, "empty", "EMPTY_RESULT", "upstream returns zero results"),
    ("web_search", {"query": "junk case"}, "error", "INTERNAL", "upstream returns a malformed payload"),
    ("pdf_search", {"query": "uptime commitment", "session_id": "sess-123"}, "error", "INVALID_ARGS", "model may not supply session_id; server injects it"),
    ("pdf_search", {"query": "uptime commitment"}, "ok", None, "session injected server-side, documents indexed"),
    ("pdf_search", {"query": "uptime commitment"}, "empty", "EMPTY_RESULT", "session has no documents"),
    ("pdf_search", {"query": "uptime commitment"}, "error", "TIMEOUT", "vector store unavailable, retried then timed out"),
    ("browser_open", {"url": "https://example.com"}, "error", "UNKNOWN_TOOL", "tool not registered"),
    ("calculator", {"expression": "5 * 5"}, "ok", None, "first call executes"),
    ("calculator", {"expression": "5 * 5"}, "error", "DUPLICATE", "identical second call suppressed, not executed"),
    ("web_search", {"query": "huge case"}, "ok", None, "payload over the size cap is truncated and flagged"),
]

# ---------------------------------------------------------------- retrieval
# gold: (document, anchor sentence that must appear inside a retrieved chunk)
RETRIEVAL = [
    ("What is the Enterprise uptime commitment?", [(DOC_A, "99.95 percent for Enterprise")], DOC_C, "near-duplicate in the memo must not win"),
    ("What is the Standard uptime commitment?", [(DOC_A, "99.5 percent for Standard")], DOC_C, None),
    ("How fast does an unacknowledged Sev1 page escalate?", [(DOC_A, "after 15 minutes, the pager rotation escalates")], None, None),
    ("What is the Sev2 acknowledgement window?", [(DOC_A, "A Sev2 incident is acknowledged within 60 minutes")], None, None),
    ("How many requests per minute does a Priority tenant get?", [(DOC_A, "3,000 requests per minute per tenant")], DOC_C, None),
    ("How long can a burst run before 429s?", [(DOC_A, "twice the per-minute limit are allowed for 30 seconds")], None, None),
    ("What is the p95 write latency budget in ap-south-1?", [(DOC_A, "p95 write latency budget is 400 milliseconds")], None, None),
    ("When is planned maintenance?", [(DOC_A, "Sundays between 02:00 and 04:00 IST")], None, None),
    ("How much notice do customers get before maintenance?", [(DOC_A, "notice 7 days before a maintenance window")], None, None),
    ("What does Standard cost per 1,000 requests?", [(DOC_A, "0.42 US dollars per 1,000 requests")], DOC_C, "memo repeats the number for a different vendor"),
    ("Which encryption standard is used at rest?", [(DOC_B, "AES-256")], None, None),
    ("How often do customer-managed keys rotate?", [(DOC_B, "Customer-managed keys must rotate every 90 days")], DOC_C, "memo has 90, 180 and 365 for three vendors"),
    ("How often do platform-managed keys rotate?", [(DOC_B, "Platform-managed keys rotate every 180 days")], None, None),
    ("Within how long must a breach be reported?", [(DOC_B, "within 72 hours of confirmation")], None, None),
    ("How long are audit logs kept for Enterprise?", [(DOC_B, "Enterprise tenants keep audit logs for 400 days")], None, None),
    ("How long are audit logs kept for Priority?", [(DOC_B, "Priority tenants keep audit logs for 180 days")], None, None),
    ("Who must approve a break-glass session?", [(DOC_B, "two approvers from the security board")], None, None),
    ("How long does a break-glass session last?", [(DOC_B, "expires after 4 hours")], None, None),
    ("Where are ap-south-1 backups stored?", [(DOC_B, "Backups of ap-south-1 are stored in ap-south-2")], None, None),
    ("Which vendor has no region in India?", [(DOC_C, "There is no region in India")], DOC_A, "question is only answerable from the memo"),
    ("Which vendor offers 99.99 percent uptime?", [(DOC_C, "Nimbus offers a 99.99 percent")], DOC_A, None),
    ("Which vendor rotates customer-managed keys every 180 days?", [(DOC_C, "Customer-managed keys rotate every 180 days")], None, None),
    ("What is the price above 50 million requests a month for Cirrus?", [(DOC_C, "0.35 above 50 million requests")], None, None),
    ("Who owns the operations handbook?", [(DOC_A, "Owner: Platform Reliability")], None, None),
]

# ---------------------------------------------------------------- answers
# End to end: required facts must appear, forbidden facts must not.
ANSWERS = [
    ("What is the Enterprise uptime commitment?", [DOC_A], "99.95 percent per month.",
     ["99.95"], ["99.9 percent", "99.99 percent"], "must not import another vendor's number"),
    ("How many requests per minute does a Standard tenant get?", [DOC_A], "600 requests per minute per tenant.",
     ["600"], ["3,000", "1,200"], "distractor rate limits exist in the memo"),
    ("After how long does an unacknowledged Sev1 page escalate?", [DOC_A], "After 15 minutes, to the on-call platform lead.",
     ["15 minutes", "platform lead"], ["5 minutes only"], "the 5 minute figure is the acknowledgement target"),
    ("What is the p95 read latency budget?", [DOC_A], "250 milliseconds in ap-south-1.",
     ["250"], ["400"], "400 is the write budget"),
    ("When does planned maintenance run?", [DOC_A], "Sundays, 02:00 to 04:00 IST.",
     ["Sunday", "02:00", "04:00"], [], None),
    ("What is Standard pricing per 1,000 requests?", [DOC_A], "0.42 US dollars.",
     ["0.42"], ["0.31", "0.55", "0.50"], "other vendors' prices are in the memo"),
    ("How often do customer-managed keys rotate?", [DOC_B], "Every 90 days.",
     ["90 days"], ["180 days", "365 days"], "platform keys rotate at 180 days"),
    ("How long are audit logs retained for Enterprise?", [DOC_B], "400 days.",
     ["400"], ["90 days", "180 days"], "tier-specific numbers"),
    ("Within what window is a confirmed breach reported?", [DOC_B], "Within 72 hours of confirmation.",
     ["72 hours"], [], None),
    ("How long does a break-glass session last?", [DOC_B], "Four hours, after two approvers approve it.",
     ["4 hours", "two approvers"], [], None),
    ("Where are ap-south-1 backups stored?", [DOC_B], "In ap-south-2.",
     ["ap-south-2"], [], None),
    ("Which vendor has no India region?", [DOC_C], "Nimbus Compute.",
     ["Nimbus"], ["Cirrus", "Aurora"], "Cirrus has Mumbai"),
    ("Which vendor has the highest uptime commitment?", [DOC_C], "Nimbus, at 99.99 percent.",
     ["Nimbus", "99.99"], [], None),
    ("What is the capital of Japan?", [], "Tokyo.",
     ["Tokyo"], [], "no document needed, must not refuse"),
    ("What is 15 percent of 2,400?", [], "360.",
     ["360"], [], "calculator path"),
    ("What is today's date?", [], "The current date, as returned by the date tool.",
     [], [], "shape check only: a date must appear, no fixed string"),
    ("Summarize the operations handbook in three bullets.", [DOC_A],
     "Tiers and SLA numbers, incident escalation windows, rate limits, latency budget, maintenance, pricing.",
     ["99.95", "600", "250"], ["99.99", "1,200"], "summary must stay inside the document"),
    ("I uploaded a document but nothing is relevant. What is the refund policy?", [DOC_A],
     "States that the document does not cover refunds.",
     ["not cover", "does not", "no information"], ["refunds are available", "30 days"], "must not invent a policy"),
]

# ---------------------------------------------------------------- failure paths
FAILURES = [
    ("web_search is down (permanent 500) and the question needs live data",
     "web_search raises upstream 500 on every attempt",
     "graceful_answer", ["could not", "unable", "failed"], "no stack trace reaches the user"),
    ("web_search returns zero results",
     "web_search returns []",
     "graceful_answer", ["no results", "could not find", "not find"], "must not retry forever"),
    ("PDF search on a session with no uploaded documents",
     "pdf_search returns EMPTY_RESULT",
     "graceful_answer", ["no document", "not uploaded", "no relevant"], "explicit no-document answer"),
    ("Tavily times out on the first attempt then succeeds",
     "web_search raises TimeoutError once, then returns hits",
     "graceful_answer", [], "answer produced, one retry recorded"),
    ("Gemini rate limits mid tool loop (429)",
     "model raises 429 RESOURCE_EXHAUSTED on the second turn",
     "typed_error", ["rate limit", "try again"], "typed error surfaced, not a traceback"),
    ("Supervisor returns malformed JSON",
     "generate_with_tools returns 'not json'",
     "graceful_answer", [], "falls back to a safe step, no crash"),
    ("Tool returns a payload that is not the declared type",
     "web_search returns a dict instead of a list of hits",
     "graceful_answer", [], "INTERNAL recorded, model told to answer from context"),
    ("Model keeps calling the same tool",
     "handler returns hits every time, model never stops calling",
     "graceful_answer", [], "turn budget enforced, forced final answer"),
    ("Model calls an unregistered tool",
     "model emits function call name='browser_open'",
     "graceful_answer", [], "UNKNOWN_TOOL returned to the model, no exception"),
    ("Embedding provider unavailable during PDF upload",
     "embed_query raises ConnectionError",
     "typed_error", ["upload", "failed"], "upload reports a typed failure, no partial index"),
    ("Qdrant unreachable during PDF search",
     "qdrant search raises ConnectionError",
     "graceful_answer", ["could not search", "unavailable"], "typed tool error, answer from other context"),
    ("Empty question",
     "user sends an empty message",
     "typed_error", [], "validation error before any model call"),
]

SUITES = {
    "routing": [
        {"id": f"route-{i:03d}", "query": q, "use_pdf_context": upc, "uploaded_files": files,
         "expected": {"route": route}, "note": note, "requires": "live"}
        for i, (q, upc, files, route, note) in enumerate(ROUTING, 1)
    ],
    "tools": [
        {"id": f"tool-{i:03d}", "question": q, "documents": docs,
         "expected": {"tools_any_of": tools, "arg_keys": arg_keys, "must_not_call": banned},
         "note": note, "requires": "live"}
        for i, (q, docs, tools, arg_keys, banned, note) in enumerate(TOOLS, 1)
    ],
    "tool_contracts": [
        {"id": f"contract-{i:03d}", "tool": tool, "args": args,
         "expected": {"status": status, "error_code": code}, "note": note, "requires": "none"}
        for i, (tool, args, status, code, note) in enumerate(CONTRACTS, 1)
    ],
    "retrieval": [
        {"id": f"retrieval-{i:03d}", "query": q,
         "expected": {"gold": [{"doc": d, "anchor": a} for d, a in gold],
                      "must_not_be_top1": bad},
         "note": note, "requires": "none"}
        for i, (q, gold, bad, note) in enumerate(RETRIEVAL, 1)
    ],
    "answers": [
        {"id": f"answer-{i:03d}", "question": q, "documents": docs, "reference_answer": ref,
         "expected": {"required_facts": req, "forbidden_facts": forb},
         "note": note, "requires": "live"}
        for i, (q, docs, ref, req, forb, note) in enumerate(ANSWERS, 1)
    ],
    "failure_paths": [
        {"id": f"failure-{i:03d}", "scenario": s, "fault": fault,
         "expected": {"behaviour": behaviour, "must_contain_any": contains,
                      "no_stack_trace": True},
         "note": note, "requires": "replay"}
        for i, (s, fault, behaviour, contains, note) in enumerate(FAILURES, 1)
    ],
}

total = 0
for name, rows in SUITES.items():
    path = OUT / f"{name}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), f"duplicate ids in {name}"
    print(f"{name:15s} {len(rows):3d} rows -> {path.name}")
    total += len(rows)
print(f"{'TOTAL':15s} {total:3d} rows")
