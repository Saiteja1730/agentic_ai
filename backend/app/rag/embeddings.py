"""Google GenAI text-embedding-004 API wrapper for document embedding."""
from functools import lru_cache
from google.genai import types

from app.config.settings import get_settings
from app.llm.gemini import get_client
from app.utils.logger import get_logger
from app.utils.retry import async_retry
from langsmith import traceable

settings = get_settings()
logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_embedding_dim() -> int:
    return settings.EMBEDDING_DIM


@traceable(run_type="llm")
@async_retry(max_attempts=3, base_delay=1.5)
async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts asynchronously using Google's GenAI embedding API."""
    if not texts:
        return []
        
    client = get_client()
    candidate_models = [settings.EMBEDDING_MODEL, "gemini-embedding-2", "text-embedding-004"]
    # De-duplicate candidate models preserving order
    models_to_try = list(dict.fromkeys([m for m in candidate_models if m]))
    
    last_exception = None
    for model_name in models_to_try:
        try:
            logger.info("Embedding batch of %d texts using %s API...", len(texts), model_name)
            response = await client.aio.models.embed_content(
                model=model_name,
                contents=texts,
                config=types.EmbedContentConfig(
                    output_dimensionality=settings.EMBEDDING_DIM
                )
            )
            if response and response.embeddings:
                return [e.values for e in response.embeddings]
        except Exception as exc:
            last_exception = exc
            logger.warning("Model %s failed for embed_content: %s. Trying fallback model...", model_name, exc)
            
    logger.error("All embedding models failed: %s", last_exception)
    return [[0.0] * settings.EMBEDDING_DIM for _ in texts]


async def embed_query(text: str) -> list[float]:
    """Embed a single query string."""
    vectors = await embed_texts([text])
    return vectors[0] if vectors else [0.0] * settings.EMBEDDING_DIM
