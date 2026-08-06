"""High level retrieval API combining embeddings + Qdrant search."""
from app.config.settings import get_settings
from app.rag import qdrant_store
from app.rag.chunker import chunk_text_parent_child

async def index_document(session_id: str, filename: str, raw_text: str) -> int:
    """Chunk (parent-child hierarchy), embed child vectors, and store parent context."""
    chunk_items = chunk_text_parent_child(raw_text)
    if not chunk_items:
        return 0
    child_texts = [item.text for item in chunk_items]
    parent_texts = [item.parent_text or item.text for item in chunk_items]
    
    vectors = await embed_texts(child_texts)
    count = await qdrant_store.upsert_chunks(
        session_id, filename, child_texts, vectors, parent_chunks=parent_texts
    )
    logger.info("Indexed %s parent-child chunks from %s for session %s", count, filename, session_id)
    return count


from app.rag.retrievers import HybridRetriever

_hybrid_retriever = None

def get_hybrid_retriever():
    global _hybrid_retriever
    if _hybrid_retriever is None:
        _hybrid_retriever = HybridRetriever()
    return _hybrid_retriever

async def retrieve_relevant_chunks(
    session_id: str,
    query: str,
    top_k: int = None,
) -> list[dict]:
    top_k = top_k or settings.TOP_K
    retriever = get_hybrid_retriever()
    return await retriever.retrieve(query, session_id, top_k=top_k)
