"""Two-stage relevance reranker for evidence chunks.

Supports both high-speed local Cross-Encoder models (e.g., BGE Reranker)
and zero-shot Gemini API reranking as a reliable fallback.
"""
from typing import Any, Optional

from app.llm.gemini import generate_json
from app.utils.logger import get_logger
from langsmith import traceable

logger = get_logger(__name__)

# Check if sentence_transformers is available for local Cross-Encoder reranking
_cross_encoder_model = None
_sentence_transformers_available = False

try:
    from sentence_transformers import CrossEncoder
    _sentence_transformers_available = True
except ImportError:
    _sentence_transformers_available = False


SYSTEM_INSTRUCTION = """You are a precise document ranking assistant.
Your task is to rank the relevance of a list of documents to a user's research query.
Review the documents and output a JSON list of objects containing the index of the document (0-based), a relevance score from 0 to 100, and a brief reasoning for the score.

Respond ONLY with valid JSON in the exact shape:
{
  "rankings": [
    {
      "index": <int>,
      "score": <float>,
      "reasoning": "<brief explanation>"
    },
    ...
  ]
}"""


class GeminiRelevanceReranker:
    """Reranks retrieved documents using Gemini LLM structured outputs."""

    @traceable(run_type="llm")
    async def rerank(self, query: str, documents: list[dict[str, Any]], top_k: int = 15) -> list[dict[str, Any]]:
        """Asynchronously reranks documents using Gemini API."""
        if not documents:
            return []

        logger.info("[GeminiReranker] Reranking %d documents using Gemini API...", len(documents))

        formatted_docs = []
        for idx, doc in enumerate(documents):
            text = doc.get("snippet") or doc.get("text") or ""
            formatted_docs.append(f"Document [{idx}]: {text}")

        docs_text = "\n\n".join(formatted_docs)
        prompt = (
            f"User Query: {query}\n\n"
            f"Documents to rank:\n{docs_text}\n\n"
            "Analyze and rank the documents based on their relevance to the query."
        )

        try:
            result = await generate_json(prompt, system_instruction=SYSTEM_INSTRUCTION, temperature=0.1)
            rankings = result.get("rankings", [])

            ranked_docs = []
            for rank in rankings:
                idx = rank.get("index")
                if idx is not None and 0 <= idx < len(documents):
                    doc = documents[idx].copy()
                    doc["score"] = float(rank.get("score", 0.0))
                    doc["rerank_reasoning"] = rank.get("reasoning", "")
                    ranked_docs.append(doc)

            seen_indices = {rank.get("index") for rank in rankings if rank.get("index") is not None}
            for idx, doc in enumerate(documents):
                if idx not in seen_indices:
                    d = doc.copy()
                    d["score"] = 0.0
                    ranked_docs.append(d)

            ranked = sorted(ranked_docs, key=lambda x: x.get("score", 0.0), reverse=True)
            return ranked[:top_k]

        except Exception as exc:
            logger.error("[GeminiReranker] Relevance reranking failed: %s. Returning raw results.", exc)
            return documents[:top_k]


class LocalCrossEncoderReranker:
    """Reranks retrieved documents using a local Cross-Encoder transformer model."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        global _cross_encoder_model
        if _cross_encoder_model is None and _sentence_transformers_available:
            try:
                logger.info("[CrossEncoder] Loading local model '%s'...", self.model_name)
                _cross_encoder_model = CrossEncoder(self.model_name)
            except Exception as exc:
                logger.warning("[CrossEncoder] Could not load model '%s': %s", self.model_name, exc)
        return _cross_encoder_model

    async def rerank(self, query: str, documents: list[dict[str, Any]], top_k: int = 15) -> list[dict[str, Any]]:
        if not documents:
            return []

        model = self._get_model()
        if not model:
            # Fall back to Gemini Reranker if model unavailable
            fallback = GeminiRelevanceReranker()
            return await fallback.rerank(query, documents, top_k=top_k)

        try:
            logger.info("[CrossEncoder] Scoring %d (Query, Doc) pairs locally...", len(documents))
            pairs = [(query, doc.get("snippet") or doc.get("text") or "") for doc in documents]
            scores = model.predict(pairs)

            ranked_docs = []
            for doc, score in zip(documents, scores):
                d = doc.copy()
                d["score"] = float(score)
                d["rerank_reasoning"] = "Local Cross-Encoder score"
                ranked_docs.append(d)

            ranked = sorted(ranked_docs, key=lambda x: x.get("score", 0.0), reverse=True)
            return ranked[:top_k]

        except Exception as exc:
            logger.warning("[CrossEncoder] Local scoring failed: %s. Falling back to Gemini Reranker.", exc)
            fallback = GeminiRelevanceReranker()
            return await fallback.rerank(query, documents, top_k=top_k)


# Unified Factory
_default_reranker = None

def get_reranker():
    """Return the active reranker instance (CrossEncoder if available, Gemini fallback otherwise)."""
    global _default_reranker
    if _default_reranker is None:
        if _sentence_transformers_available:
            _default_reranker = LocalCrossEncoderReranker()
        else:
            _default_reranker = GeminiRelevanceReranker()
    return _default_reranker
