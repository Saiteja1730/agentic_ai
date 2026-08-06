"""Splits raw document text into overlapping chunks and parent-child hierarchies."""
import re
from dataclasses import dataclass
from typing import Optional

from app.config.settings import get_settings

settings = get_settings()


@dataclass
class ChunkItem:
    text: str
    parent_text: Optional[str] = None
    chunk_index: int = 0


def _split_sentences(text: str) -> list[str]:
    """Lightweight sentence splitter avoiding heavy NLP dependencies."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(
    text: str,
    chunk_size: int = None,
    overlap: int = None,
) -> list[str]:
    """Chunk text into ~chunk_size character windows, respecting sentence
    boundaries where possible, with `overlap` characters shared between
    consecutive chunks to preserve context continuity."""
    chunk_size = chunk_size or settings.CHUNK_SIZE
    overlap = overlap or settings.CHUNK_OVERLAP

    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    sentences = _split_sentences(text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= chunk_size:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if overlap and current else ""
            current = f"{tail} {sentence}".strip()

    if current:
        chunks.append(current)

    final_chunks: list[str] = []
    for c in chunks:
        if len(c) <= chunk_size * 1.5:
            final_chunks.append(c)
            step = max(1, chunk_size - overlap)
            for i in range(0, len(c), step):
                final_chunks.append(c[i : i + chunk_size])

    return final_chunks


def chunk_text_parent_child(
    text: str,
    parent_chunk_size: int = 1200,
    child_chunk_size: int = 300,
    overlap: int = 50,
) -> list[ChunkItem]:
    """Parent Document Retriever Chunker:
    Splits text into larger Parent Chunks for rich LLM context,
    and smaller Child Chunks for high-precision vector similarity matching.
    """
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    parent_chunks = chunk_text(text, chunk_size=parent_chunk_size, overlap=overlap * 2)
    items: list[ChunkItem] = []
    chunk_idx = 0

    for parent in parent_chunks:
        children = chunk_text(parent, chunk_size=child_chunk_size, overlap=overlap)
        for child in children:
            items.append(
                ChunkItem(
                    text=child,
                    parent_text=parent,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1

    return items
