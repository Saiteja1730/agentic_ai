"""Local cross-encoder reranker that runs on onnxruntime, no torch.

Model: ms-marco-MiniLM-L-6-v2 exported to ONNX. It scores (query, passage)
pairs jointly, which is the point of a cross-encoder: the two texts see each
other, unlike the bi-encoder used for the vector search.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from app.config.settings import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class OnnxCrossEncoder:
    """Scores query-passage pairs; higher is more relevant."""

    def __init__(self, model_path: str | None = None, tokenizer_path: str | None = None) -> None:
        base = Path(model_path or settings.ONNX_RERANKER_PATH)
        tokenizer_file = Path(tokenizer_path) if tokenizer_path else base.parent.parent / "tokenizer.json"
        if not base.exists():
            raise FileNotFoundError(f"ONNX reranker not found at {base}")
        if not tokenizer_file.exists():
            raise FileNotFoundError(f"Tokenizer not found at {tokenizer_file}")
        self.session = ort.InferenceSession(str(base), providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        encodings = self.tokenizer.encode_batch([(query, passage) for passage in passages])
        input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
        attention = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)
        feeds: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.array([enc.type_ids for enc in encodings], dtype=np.int64)
        logits = self.session.run(None, {k: v for k, v in feeds.items() if k in self.input_names})[0]
        raw = logits.reshape(-1).astype(float)
        # ms-marco heads are trained with a sigmoid on a single logit
        return [1.0 / (1.0 + math.exp(-value)) for value in raw]


_encoder: OnnxCrossEncoder | None = None


def get_cross_encoder() -> OnnxCrossEncoder | None:
    global _encoder
    if _encoder is None:
        try:
            _encoder = OnnxCrossEncoder()
            logger.info("Loaded ONNX cross-encoder from %s", settings.ONNX_RERANKER_PATH)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cross-encoder unavailable: %s", exc)
            return None
    return _encoder


def rerank(query: str, documents: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    encoder = get_cross_encoder()
    if encoder is None or not documents:
        return documents[:top_k]
    passages = [f"{doc.get('filename', '')} {doc.get('text', '')}"[:2000] for doc in documents]
    scores = encoder.score(query, passages)
    scored = []
    for doc, score in zip(documents, scores):
        item = dict(doc)
        item["rerank_score"] = round(float(score), 4)
        scored.append(item)
    scored.sort(key=lambda d: d["rerank_score"], reverse=True)
    return scored[:top_k]
