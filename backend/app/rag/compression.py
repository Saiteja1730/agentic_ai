"""Contextual compression: keep only the parts of a chunk that bear on the question.

Extractive and deterministic on purpose. A model-based compressor costs a call
per chunk and is hard to score; sentence selection is measurable, cheap, and its
effect on tokens sent can be counted exactly.

Scoring combines three signals:
  * overlap with the question's content words,
  * whether the sentence carries a number, date or capitalised entity the
    question mentions (the facts these documents are asked about),
  * a small bonus for the sentence that opens the chunk, which usually names
    the section.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"[a-z0-9][a-z0-9\-\.%]*")
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "for",
    "and", "or", "what", "which", "how", "does", "do", "did", "with", "by", "at",
    "it", "its", "this", "that", "these", "those", "from", "as", "be", "been",
    "there", "their", "when", "where", "who", "why", "many", "much", "per",
}


@dataclass
class CompressionResult:
    chunks: list[dict[str, Any]]
    original_chars: int = 0
    compressed_chars: int = 0
    sentences_kept: int = 0
    sentences_dropped: int = 0
    trace: dict[str, Any] = field(default_factory=dict)

    @property
    def ratio(self) -> float:
        if not self.original_chars:
            return 1.0
        return round(self.compressed_chars / self.original_chars, 4)


def _content_words(text: str) -> set[str]:
    return {w for w in WORD.findall(text.lower()) if w not in STOPWORDS and len(w) > 2}


def _score(sentence: str, question_words: set[str], position: int) -> float:
    words = _content_words(sentence)
    if not words:
        return 0.0
    overlap = len(words & question_words) / max(1, len(question_words))
    numbers = 1.0 if re.search(r"\d", sentence) else 0.0
    capitalised = 1.0 if re.search(r"\b[A-Z][a-zA-Z]{2,}", sentence) else 0.0
    opening = 0.25 if position == 0 else 0.0
    return overlap * 2.0 + numbers * 0.5 + capitalised * 0.25 + opening


def compress_chunk(question: str, text: str, max_chars: int = 600) -> str:
    """Keep the sentences that score above the chunk's own mean, up to max_chars."""
    question_words = _content_words(question)
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(text) if s.strip()]
    if len(sentences) <= 2:
        return text[:max_chars]

    scored = [(idx, sentence, _score(sentence, question_words, idx)) for idx, sentence in enumerate(sentences)]
    best = max(score for _, _, score in scored)
    if best <= 0:
        return sentences[0][:max_chars]

    keep_threshold = best * 0.45
    kept = [sentence for _, sentence, score in scored if score >= keep_threshold]
    if not kept:
        kept = [max(scored, key=lambda item: item[2])[1]]

    out = ""
    for sentence in kept:
        if len(out) + len(sentence) + 1 > max_chars:
            break
        out = f"{out} {sentence}".strip()
    return out or sentences[0][:max_chars]


def compress(question: str, chunks: list[dict[str, Any]], max_chars_per_chunk: int = 600) -> CompressionResult:
    """Compress every chunk, keeping its metadata and recording what was cut."""
    out: list[dict[str, Any]] = []
    original = compressed = kept = dropped = 0
    for chunk in chunks:
        text = chunk.get("text") or ""
        short = compress_chunk(question, text, max_chars=max_chars_per_chunk)
        item = dict(chunk)
        item["text"] = short
        item["compressed"] = len(short) < len(text)
        out.append(item)
        original += len(text)
        compressed += len(short)
        kept += len(SENTENCE_SPLIT.findall(short)) + 1
        dropped += max(0, len(SENTENCE_SPLIT.findall(text)) - len(SENTENCE_SPLIT.findall(short)))
    return CompressionResult(
        chunks=out,
        original_chars=original,
        compressed_chars=compressed,
        sentences_kept=kept,
        sentences_dropped=dropped,
        trace={
            "original_chars": original,
            "compressed_chars": compressed,
            "ratio": round(compressed / original, 4) if original else 1.0,
        },
    )
