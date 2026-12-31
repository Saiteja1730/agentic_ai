"""High level retrieval API: index a document, then retrieve from it."""
from __future__ import annotations

from app.config.settings import get_settings
from app.rag import qdrant_store
from app.rag.chunker import chunk_text_parent_child
from app.rag.contextual import context_prefixes
from app.rag.embeddings import embed_texts
from app.rag.pipeline import RetrievalConfig, retrieve
from app.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


async def index_document(session_id: str, filename: str, raw_text: str) -> int:
    """Chunk (parent-child), optionally add contextual prefixes, embed and store."""
    chunk_items = chunk_text_parent_child(raw_text)
    if not chunk_items:
        return 0
    child_texts = [item.text for item in chunk_items]
    parent_texts = [item.parent_text or item.text for item in chunk_items]

    if settings.RAG_CONTEXTUAL:
        # One context line per unique parent, reused by all of its children.
        unique_parents = list(dict.fromkeys(parent_texts))
        prefixes = await context_prefixes(filename, unique_parents)
        prefix_by_parent = dict(zip(unique_parents, prefixes))
        child_texts = [
            f"{prefix_by_parent[parent]}\n{child}" if prefix_by_parent.get(parent) else child
            for child, parent in zip(child_texts, parent_texts)
        ]

    try:
        vectors = await embed_texts(child_texts)
    except Exception as exc:  # noqa: BLE001
        logger.error("Embedding failed for %s; document not indexed: %s", filename, exc)
        return 0
    count = await qdrant_store.upsert_chunks(
        session_id, filename, child_texts, vectors, parent_chunks=parent_texts
    )
    logger.info("Indexed %s parent-child chunks from %s for session %s", count, filename, session_id)
    return count


async def retrieve_relevant_chunks(
    session_id: str,
    query: str,
    top_k: int | None = None,
    config: RetrievalConfig | None = None,
) -> list[dict]:
    """Run the retrieval pipeline and return the ranked chunks."""
    if config is None:
        config = RetrievalConfig.from_settings()
        if top_k:
            config.top_k = top_k
    result = await retrieve(query, session_id, config=config)
    return result.chunks
