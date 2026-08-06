# Agentic AI Research Assistant

> An Enterprise-Grade **Multi-Agent AI Research Assistant** built with **LangGraph**, **FastAPI**, **Gemini 2.5 Flash**, **Qdrant**, and a **React + TypeScript** frontend. It features an LLM Intent Router, 2-Stage Hybrid RAG (Dense Vector + BM25 + BGE Cross-Encoder), Parent-Child Document Retrieval, Nested Subgraphs, and automated RAGAS Evaluation Metrics — streaming every agent execution step via Server-Sent Events (SSE).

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

Run the automated evaluation and regression suite:

```bash
cd backend
.venv\Scripts\python.exe -m tests.test_eval_suite
```

Output:
```text
Sample count: 2 | Faithfulness: 1.00 | Precision: 1.00 | Relevance: 1.00
ALL EVALUATION TESTS PASSED SUCCESSFULLY!
```

---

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
