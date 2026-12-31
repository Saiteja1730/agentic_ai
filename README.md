# Agentic AI Research Assistant

> A **multi-agent research assistant** built with **LangGraph 1.x**, **FastAPI**, **Gemini**, **Qdrant** and a **React + TypeScript** frontend. It has an LLM intent router, hybrid retrieval (dense + BM25 with reciprocal rank fusion), a local cross-encoder rerank, parent-child document retrieval, tools served over **MCP**, and a measured evaluation suite with a CI regression gate. Every execution step streams to the UI over Server-Sent Events.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture Diagram](#architecture-diagram)
3. [Tech Stack](#tech-stack)
4. [Folder Structure](#folder-structure)
5. [Key Production Features](#key-production-features)
6. [Multi-Agent Workflow & Subgraphs](#multi-agent-workflow--subgraphs)
7. [Smart Router Logic](#smart-router-logic)
8. [Advanced RAG Pipeline](#advanced-rag-pipeline)
9. [Evaluation & RAGAS Benchmarking](#evaluation--ragas-benchmarking)
10. [Installation (Local)](#installation-local)
11. [Environment Variables](#environment-variables)
12. [Docker Deployment](#docker-deployment)
13. [API Reference](#api-reference)
14. [Engineering Roadmap (Sprints)](#engineering-roadmap-sprints)
15. [License](#license)

---

## Measured results

Every number below was produced by `backend/app/eval/cli.py` on the datasets in
`backend/eval/datasets/` and is reproducible with the commands at the end of this
section. Nothing here is estimated. Numbers that have not been run yet say
**pending** rather than being left out.

### Tool layer

| Suite | Cases | Result |
|---|---|---|
| Tool contracts (typed args, retries, timeouts, budgets, failure paths) | 27 | **27 / 27 pass**, offline, no API key |
| Tool selection by the model (right tool, right arguments, banned tools) | 22 | **21 scored**: precision 0.783, recall 0.900, F1 0.837, argument validity 0.952, banned-tool rate 0.095 |
| Guardrails (input, evidence, tool-call, output) | 23 | **23 / 23 pass**, offline |
| Metadata filters applied at query time | 9 | **9 / 9 pass** |
| Failure paths (upstream down, empty, junk, budget, approval, injection) | 12 | **12 / 12 pass**, offline |

The contract suite covers: valid call, missing argument, extra argument, wrong
type, unparseable expression, division by zero, code execution attempt refused,
unknown tool, model-supplied session id rejected, timeout after retries,
rate-limited then successful (3 attempts), permanent upstream failure, empty
result, malformed upstream payload, duplicate call suppressed, result size cap.

### Router

| Router | Correct | Accuracy |
|---|---|---|
| LLM intent router | 37 / 40 | **0.925** |
| Deterministic fallback router | 36 / 40 | **0.900** |

### Retrieval, 24 gold-labelled questions, 136 chunks, same set for every row

Gold labels are document plus an anchor sentence, so a chunk counts only if it
actually contains the fact, not merely the right file. The corpus contains a
near-duplicate vendor memo with the same vocabulary and different numbers, so
precision is testable.

| Variant | recall@5 | MRR | nDCG@5 | wrong document ranked first |
|---|---|---|---|---|
| v0 dense vector search only (previous behaviour) | 0.958 | 0.858 | 0.882 | 4.2% |
| v1 + hybrid dense + BM25 with reciprocal rank fusion | **1.000** | 0.924 | 0.919 | 12.5% |
| v2 + local ONNX cross-encoder rerank | 0.958 | 0.875 | 0.907 | 4.2% |
| v3 + query rewriting | 0.958 | 0.854 | 0.897 | 8.3% |
| v4 + contextual chunk prefixes | 0.958 | **0.889** | **0.922** | 4.2% |
| v5 + CRAG-style correction | pending | pending | pending | pending |
| v6 = v4 + contextual compression | 0.958 | 0.889 | 0.922 | 4.2% |

Read honestly: hybrid search finds a gold passage in the top five for every
question but pulls the distractor document to rank one more often. The
cross-encoder fixes the distractor problem and gives back one gold passage that
fusion had at rank five. Query rewriting with a generic prompt buys nothing on
this corpus, because the rewrites come back as near-duplicates of the question.
Contextual chunks give the best ranking quality of the variants measured. The
CRAG correction stage is implemented and switchable but its run hit the free-tier
quota mid-measurement, so it is reported as pending rather than claimed.

### Contextual compression

Same 24 questions, same retrieval quality, far less text sent to the model.

| Configuration | recall@5 | MRR | nDCG@5 | mean context chars per query | estimated tokens per query |
|---|---|---|---|---|---|
| v4, uncompressed | 0.958 | 0.889 | 0.922 | 4,851 | 1,213 |
| v6, compressed | 0.958 | 0.889 | 0.922 | **1,485** | **371** |

A 69 percent reduction in context characters with no change in any retrieval
metric, because the compressor keeps the sentences that carry the question's
terms, numbers and named entities. It is extractive and deterministic, not a
model call, so it adds no latency and no cost of its own.

### Metadata filters

Nine cases, all passing: filter by filename, by document type, by index date,
and combinations. The filter is applied inside the vector search and inside the
lexical search, so an excluded document cannot come back through either path. A
filter that matches nothing returns an empty result rather than an error.

### Guardrails

23 cases, all passing, enforced in code rather than described in a prompt.

| Check | Where it runs | Cases |
|---|---|---|
| Input | before any model call, in the chat endpoint | 8 |
| Evidence | on retrieved text and on every tool result, before the model reads it | 5 |
| Tool call | allow-list and write-approval gate in the executor | 4 |
| Output | before the answer returns | 6 |

### Token accounting

Every model call records prompt and completion tokens into a ledger keyed by
model; every evaluation report carries the totals. A measured run of nine calls
reported 4,593 prompt and 204 completion tokens.

### Answers, retrieval-augmented QA

| Metric | Value | n |
|---|---|---|
| Required fact coverage | **0.824** | 18 |
| Forbidden fact rate (wrong tier or vendor number) | **0.000** | 18 |
| Fully correct | **0.778** | 18 |

Four rows miss, and they are worth naming rather than averaging away: one
document question where retrieval returned the wrong passage, one where the
answer gave the number but not the qualifying clause, one summary request that a
three-sentence answer cannot satisfy, and one where the answer did not say
plainly that the documents do not cover the topic. The LLM-judge scores
(faithfulness, relevance, context precision) are still pending; the numbers above
are deterministic fact checks, not judge output.

### Router caveat

The router figures (37 of 40 with the LLM, 36 of 40 with the deterministic
fallback) were measured before the harness started excluding rows that fell back
because of a free-tier rate limit. Four rows in that run hit the limit. Treat
0.925 as a floor rather than a clean number; the harness now records which path
answered each row and reports the two separately.

### Versions

Installed and exercised in this environment (Python 3.10.12):

| Package | Version used | Newest published |
|---|---|---|
| google-genai | 2.33.0 | 3.12.0 (requires Python 3.11+) |
| langgraph | 1.2.25 | 1.3.6 (requires Python 3.11+) |
| mcp | 2.3.0 | 2.4.1 (requires Python 3.11+) |
| qdrant-client | 1.20.1 | 1.21.0 |
| pydantic | 2.14.4 | 2.14.4 |
| onnxruntime | 1.23.2 | 1.32.0 |
| langchain-core | 1.7.7 | 1.7.7 |
| Model | gemini-2.5-flash for generation, gemini-3.5-flash-lite for routing, rewriting and grading | the 3.x flash models returned 503 on this key during the run |

The previous project pinned google-genai 0.5.0, langgraph 0.2.62 and langsmith
0.2.11, and hand-wrote the model-facing tool schemas a second time.

### What changed in the tool layer

- One catalog (`app/tools/catalog.py`): each tool has a Pydantic argument model,
  a timeout, a retry policy and its hidden server-side arguments. The schema sent
  to the model is generated from the same Pydantic model the executor validates
  against, so the two cannot drift.
- The tools now live in an MCP server (`app/mcp_server/server.py`, mcp 2.x over
  stdio). The client discovers them with `list_tools`, and at startup compares the
  server's advertised arguments with the local catalog, failing loudly on drift.
- Typed error codes with a model-facing sentence each: `INVALID_ARGS`,
  `UNKNOWN_TOOL`, `TIMEOUT`, `RATE_LIMITED`, `UPSTREAM_ERROR`, `EMPTY_RESULT`,
  `INTERNAL`, `DUPLICATE`, `BUDGET_EXCEEDED`.
- Retries with jittered exponential backoff only on transient codes, per-tool
  timeouts, a result size cap, duplicate suppression, and a structured record per
  call (tool, status, attempts, latency).
- `session_id` is no longer a model argument. A model that sends one gets
  `INVALID_ARGS`; the client injects the real session at dispatch.
- The agent loop is bounded by turns, total calls and a wall-clock deadline, and
  forces a final answer with tool calling switched off when the budget is spent.

### Where LangChain is used

`langchain-core` 1.7.7 builds the router and supervisor prompts with
`ChatPromptTemplate` and parses their output with `PydanticOutputParser`, so the
format instructions and the validated output contract come from one Pydantic
model and a malformed generation fails validation instead of being parsed
loosely. The graph itself is LangGraph; LangChain is not a second agent
framework here and nothing else depends on it.

### Reproducing

```bash
cd backend
python -m pytest tests -q                 # unit tests, no network
python -m app.eval.cli --mode offline --gate    # offline suite + regression gate
python -m app.eval.cli --mode live --suite retrieval   # needs GOOGLE_API_KEY
```

Set `GEMINI_MIN_INTERVAL_S=4.5` to stay inside the free tier's per-minute limits.
The ONNX reranker is not committed (91 MB); fetch it with
`python scripts/fetch_reranker.py`.

---

## Project Overview

The **Agentic AI Research Assistant** is an autonomous multi-agent research machine designed to handle complex research tasks. It answers questions by:

- **Classifying Query Intent**: Uses a context-aware LLM router with session file awareness and confidence thresholds.
- **Executing 2-Stage Hybrid RAG**: Retrieves documents using child vector embeddings (Qdrant) + BM25 (RRF), restoring parent chunk context, and reranking via BGE Cross-Encoder.
- **Searching Live Web**: Parallel web crawling via Tavily Search API.
- **Synthesizing & Critiquing**: Executes an isolated **Synthesis Subgraph** where Writer and Critic agents evaluate report drafts on a 5-point quality scale.
- **Streaming Execution**: Streams every agent step directly to the React frontend via Server-Sent Events (SSE).

---

## Architecture Diagram

```
                              User Query
                                   │
                                   ▼
                       FastAPI (/api/chat) ──SSE──► React UI
                                   │
                                   ▼
                       LLM Intent Router
                                   │
      ┌────────────────────────────┼───────────────────────────┐
      ▼                            ▼                           ▼
GENERAL_SIMPLE                PDF_SIMPLE                  WEB_SIMPLE
(Direct Gemini)             (PDF Search)                 (Web Search)
                                   │                           │
                                   └─────────────┬─────────────┘
                                                 ▼
                                        Supervisor Agent
                                                 │
                                 ┌───────────────┴───────────────┐
                                 ▼                               ▼
                          Web Search Agent               PDF Research Agent
                             (Tavily)                (Dense + BM25 + Parent Chunk)
                                 └───────────────┬───────────────┘
                                                 ▼ (Parallel Join)
                                         Evidence Collector
                                      (Dedup + BGE Reranker)
                                                 │
                                                 ▼
                                   Synthesis & Reflection Subgraph
                                         ┌───────┴───────┐
                                         ▼               ▼
                                    Writer Agent   Critic Agent
                                         └───────┬───────┘
                                                 ▼
                                         Final Answer (SSE)
```

### LangGraph Mermaid Topology

```mermaid
graph TD
  supervisor[Supervisor Agent]
  supervisor --> planner[Planner Agent]
  supervisor -->|parallel fan-out| web_search[Web Search Agent]
  supervisor -->|parallel fan-out| pdf_search[PDF Research Agent]
  supervisor --> collector[Evidence Collector]
  supervisor --> writer[Writer Agent]
  supervisor --> critic[Critic Agent]
  supervisor --> synthesis_subgraph[Synthesis & Reflection Subgraph]
  supervisor --> direct_response[Direct Response]
  planner --> supervisor
  web_search -->|fan-in join| collector
  pdf_search -->|fan-in join| collector
  collector --> supervisor
  direct_response --> supervisor
  writer --> critic
  critic -- retry (score < 80) --> writer
  critic -- approved (score >= 80) --> supervisor
  synthesis_subgraph --> END
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **LLM Engine** | Google Gemini 2.5 Flash (`google-genai` SDK) |
| **Embeddings** | Google `text-embedding-004` (768-dimensional dense vectors) |
| **Agent Orchestration** | LangGraph `StateGraph` with typed state & checkpointers |
| **Vector Database** | Qdrant (Cosine distance, payload filter isolation) |
| **Advanced RAG** | 2-Stage: Dense (Qdrant) + Sparse (BM25) + BGE Cross-Encoder |
| **Parent Retrieval** | Parent-Child Chunking (300 char child matching / 1200 char parent context) |
| **Evaluation Framework**| RAGAS Metrics (Faithfulness, Context Precision, Answer Relevance) |
| **Web Search** | Tavily Search API |
| **Backend API** | FastAPI + Uvicorn + SSE Starlette |
| **Frontend** | React 18, TypeScript, Vite, TailwindCSS |
| **Observability** | LangSmith Tracing (`@traceable` annotations) |
| **Containerization** | Docker, Docker Compose, Nginx |

---

## Folder Structure

```
agenticai-project/
├── backend/
│   ├── app/
│   │   ├── agents/          # planner, supervisor, web_agent, pdf_agent, collector, writer, critic
│   │   ├── api/             # chat.py, upload.py, session.py, health.py, graph.py
│   │   ├── config/          # settings.py (env-driven via pydantic-settings)
│   │   ├── eval/            # metrics.py (RAGAS), runner.py (batch benchmarking)
│   │   ├── graph/           # state.py, router.py, nodes.py, builder.py, subgraphs.py
│   │   ├── llm/             # gemini.py (Google GenAI SDK wrapper)
│   │   ├── rag/             # chunker (parent-child), embeddings, qdrant_store, retriever, retrievers, reranker
│   │   ├── schemas/         # Pydantic v2 request/response schemas
│   │   ├── services/        # session_service.py (in-memory session tracking)
│   │   ├── tools/           # search.py, utilities.py
│   │   └── utils/           # logger.py, retry.py
│   ├── tests/               # test_eval_suite.py (automated test suite)
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── components/      # Sidebar, ChatWindow, MessageBubble, FileUpload, SourceCard
│   │   ├── hooks/           # useChatStream.ts (SSE over fetch/POST)
│   │   └── App.tsx
│   ├── nginx.conf
│   └── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Key Production Features

- ✅ **LLM Intent Router** — Context-aware query classification with session file awareness, low-confidence safety thresholds, and fallback handlers.
- ✅ **Parent-Child Document Retrieval** — Small child chunk vector matching combined with full parent context restoration.
- ✅ **2-Stage Hybrid RAG Reranking** — Dense Qdrant vector search + BM25 sparse keyword retrieval fused with Reciprocal Rank Fusion (RRF) and scored by a BGE Cross-Encoder.
- ✅ **Nested Subgraphs** — Encapsulated `SynthesisState` Subgraph for isolated draft synthesis and critic reflection loops.
- ✅ **Parallel Fan-Out/Fan-In Joins** — Concurrent execution of PDF and Web research nodes.
- ✅ **Quantitative RAGAS Metrics** — Automated measurement of Faithfulness (hallucination detection), Context Precision, and Answer Relevance.
- ✅ **Real-Time SSE Streaming** — Server-Sent Events stream live status, stage progress, and node execution to the UI.
- ✅ **Source Citation Badges** — Interactive UI badges linking inline claims directly to original PDF page chunks or web URLs.

---

## Smart Router Logic

```python
User Query + Active Session Uploaded Files
                    │
                    ▼
       LLM Intent Classifier (Gemini)
                    │
   ┌────────────────┼────────────────┐
   ▼                ▼                ▼
GENERAL_SIMPLE   PDF_SIMPLE       WEB_SIMPLE
 (Direct Answer)  (PDF RAG)      (Web Search)
                    │
                    ▼ (If both required)
            COMPLEX_RESEARCH (Hybrid Research)
```

- If `confidence < 0.5`, the system falls back to a safe route (`COMPLEX_RESEARCH` if files exist, else `GENERAL_SIMPLE`).
- If LLM service encounters errors, an automatic deterministic fallback classifier (`_fallback_classifier`) handles the request.

---

## Evaluation & RAGAS Benchmarking

The evaluation lives in `backend/app/eval/`. Six suites, 143 labelled cases, three
run modes (offline with no network, replay from recorded responses, live), a
recorded baseline and a gate that fails CI when a metric drops.

The previous version of this section described RAGAS-style metrics scored over two
hand-written rows that already contained their own answers, which measured the
judge prompts rather than the system. That is gone. What is actually measured, on
what dataset, with which version, is in [Measured results](#measured-results).


## Installation (Local)

### Prerequisites
- Python 3.10+
- Node.js 20+
- Docker & Docker Compose
- Google Gemini API Key

### Backend Setup

```bash
cd backend
python -m venv .venv

# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY and TAVILY_API_KEY

# Start Qdrant vector database
docker run -d -p 6333:6333 qdrant/qdrant:v1.12.4

uvicorn app.main:app --reload --port 8000
```

### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Visit `http://localhost:5173` in your browser.

---

## Environment Variables

Copy `backend/.env.example` to `backend/.env`:

| Variable | Required | Default | Description |
|---|---|---|---|
| `GOOGLE_API_KEY` | ✅ | — | Google GenAI API Key (Gemini + Embeddings) |
| `GEMINI_MODEL` | ✅ | `gemini-2.5-flash` | Gemini model name |
| `TAVILY_API_KEY` | ✅ | — | Tavily Search API Key |
| `QDRANT_URL` | ✅ | `http://qdrant:6333` | Qdrant server endpoint |
| `QDRANT_COLLECTION` | — | `research_documents` | Collection name |
| `EMBEDDING_MODEL` | — | `text-embedding-004` | Embedding model |
| `LANGSMITH_TRACING` | — | `false` | Enable LangSmith tracing |
| `LANGSMITH_API_KEY` | — | `""` | LangSmith API key |

---

## Docker Deployment

```bash
# 1. Fill environment configuration
cp backend/.env.example backend/.env

# 2. Build and launch all container services
docker-compose up --build
```

Access points:
- **Frontend App**: `http://localhost:5173`
- **FastAPI API Docs**: `http://localhost:8000/docs`
- **Qdrant Dashboard**: `http://localhost:6333/dashboard`

---

## API Reference

### `POST /api/chat`
Runs the multi-agent graph and streams state events via SSE.

### `POST /api/upload`
Uploads and indexes a PDF using Parent-Child chunking into Qdrant.

### `GET /api/session/{session_id}/files`
Lists uploaded files for a session.

### `GET /api/health`
Returns app health status and Qdrant connectivity verification.

---

## Engineering Roadmap (Sprints)

- ✅ **Sprint 1: Advanced RAG** — Parent-Child Document Retrieval & BGE Cross-Encoder Reranker.
- ✅ **Sprint 2: Advanced LangGraph** — Nested Subgraphs, Parallel Fan-Out/Fan-In Joins, Human Interrupt Breakpoints.
- ✅ **Sprint 3: RAGAS Evaluation** — Quantitative Faithfulness, Context Precision, Answer Relevance metric suite.
- ⏳ **Sprint 4: State Persistence** — PostgreSQL Chat Storage & `AsyncPostgresSaver` Checkpointer.
- ⏳ **Sprint 5: Security & Isolation** — JWT Authentication, RBAC, and multi-tenant payload isolation.
- ⏳ **Sprint 6: Async Infrastructure** — Redis Rate Limiting (`SlowAPI`) & Celery Background PDF Workers.
- ⏳ **Sprint 7: Production Observability** — Prometheus metrics, Grafana dashboards, and FinOps cost tracking.

---

## License

MIT
