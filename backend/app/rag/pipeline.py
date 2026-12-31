"""The retrieval pipeline: rewrite, hybrid search, fusion, rerank, correct.

Every stage can be switched off from settings, so each upgrade in this project can
be measured against the same questions with everything else held constant.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from app.config.settings import get_settings
from app.rag import compression, correction
from app.rag.filters import MetadataFilter
from app.rag.query_rewrite import rewrite_query
from app.rag.retrievers import BM25Retriever, DenseRetriever
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

RRF_K = 60


@dataclass
class RetrievalConfig:
    hybrid: bool = True
    rewrite: bool = True
    rerank: str = "onnx"
    correction: str = "crag"
    compress: bool = True
    top_k: int = 5
    candidates: int = 20
    filters: MetadataFilter | None = None

    @classmethod
    def from_settings(cls) -> "RetrievalConfig":
        return cls(
            hybrid=settings.RAG_HYBRID,
            rewrite=settings.RAG_QUERY_REWRITE,
            rerank=settings.RAG_RERANK,
            correction=settings.RAG_CORRECTION,
            compress=settings.RAG_COMPRESS,
            top_k=settings.TOP_K,
        )


@dataclass
class RetrievalResult:
    chunks: list[dict[str, Any]]
    queries: list[str] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)


def estimate_tokens(text: str) -> int:
    """Rough token estimate: about four characters per token."""
    return max(1, len(text) // 4)


def fuse_rrf(rankings: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Reciprocal rank fusion over several ranked lists."""
    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            key = item.get("child_text") or item.get("text") or ""
            if not key:
                continue
            items[key] = {**items.get(key, {}), **item}
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank + 1)
    fused = []
    for key, item in items.items():
        item = dict(item)
        item["score"] = round(scores[key], 6)
        fused.append(item)
    fused.sort(key=lambda d: d["score"], reverse=True)
    return fused


async def _candidates(query: str, session_id: str, config: RetrievalConfig) -> list[dict[str, Any]]:
    dense = DenseRetriever()
    if not config.hybrid:
        return await dense.retrieve(query, session_id, top_k=config.candidates, metadata=config.filters)
    lexical = BM25Retriever()
    results = await asyncio.gather(
        dense.retrieve(query, session_id, top_k=config.candidates, metadata=config.filters),
        lexical.retrieve(query, session_id, top_k=config.candidates, metadata=config.filters),
        return_exceptions=True,
    )
    lists = []
    for result in results:
        if isinstance(result, Exception):
            logger.warning("Retriever failed: %s", result)
            lists.append([])
        else:
            lists.append(result)
    return fuse_rrf(lists)


def _rerank(query: str, chunks: list[dict[str, Any]], config: RetrievalConfig) -> list[dict[str, Any]]:
    if config.rerank == "none" or not chunks:
        return chunks[: config.top_k]
    if config.rerank == "onnx":
        from app.rag.onnx_reranker import rerank as onnx_rerank

        return onnx_rerank(query, chunks, config.top_k)
    # "gemini" is handled by the caller because it needs an await
    return chunks[: config.top_k]


async def retrieve(
    question: str,
    session_id: str,
    config: RetrievalConfig | None = None,
) -> RetrievalResult:
    config = config or RetrievalConfig.from_settings()
    started = time.monotonic()
    trace: dict[str, Any] = {"stages": [], "config": config.__dict__.copy()}

    queries = await rewrite_query(question, max_queries=3) if config.rewrite else [question]
    trace["queries"] = queries

    rankings: list[list[dict[str, Any]]] = []
    for query in queries:
        rankings.append(await _candidates(query, session_id, config))
    fused = fuse_rrf(rankings) if len(rankings) > 1 else (rankings[0] if rankings else [])
    trace["stages"].append({"stage": "retrieve", "candidates": len(fused)})

    if config.rerank == "gemini":
        from app.rag.reranker import GeminiRelevanceReranker

        ranked = await GeminiRelevanceReranker().rerank(question, fused[: config.candidates], top_k=config.top_k)
    else:
        ranked = _rerank(question, fused[: config.candidates], config)
    trace["stages"].append({"stage": "rerank", "engine": config.rerank, "kept": len(ranked)})

    chunks = ranked
    if config.correction != "off" and chunks:
        scores = await correction.grade_passages(question, [c.get("text", "") for c in chunks])
        kept, best = correction.apply_grades(chunks, scores)
        trace["stages"].append({"stage": "grade", "best": best, "kept": len(kept)})
        chunks = kept
        if config.correction == "crag" and best < 1:
            better = await correction.propose_better_query(question, queries)
            if better:
                trace["queries"].append(better)
                extra = await _candidates(better, session_id, config)
                merged = fuse_rrf([chunks, extra]) if extra else chunks
                chunks = _rerank(question, merged[: config.candidates], config)
                scores = await correction.grade_passages(question, [c.get("text", "") for c in chunks])
                chunks, best = correction.apply_grades(chunks, scores)
                trace["stages"].append({"stage": "corrective_retrieve", "query": better, "best": best, "kept": len(chunks)})
                trace["corrected"] = True
    if config.compress and chunks:
        result = compression.compress(
            question, chunks, max_chars_per_chunk=settings.RAG_COMPRESS_MAX_CHARS
        )
        chunks = result.chunks
        trace["stages"].append({"stage": "compress", **result.trace})

    trace["elapsed_ms"] = int((time.monotonic() - started) * 1000)
    for chunk in chunks:
        chunk.setdefault("score", 0.0)
    return RetrievalResult(chunks=chunks[: config.top_k], queries=trace["queries"], trace=trace)


def context_and_tokens(chunks: list[dict[str, Any]]) -> tuple[str, int]:
    """Build the model-facing context and its estimated token count."""
    context = "\n\n".join(f"[{c.get('filename', 'doc')}] {c.get('text', '')}" for c in chunks)
    return context, estimate_tokens(context)
