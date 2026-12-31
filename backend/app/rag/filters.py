"""Metadata filters applied at query time.

Session scoping already existed; this is the user-facing part: narrow a search
to particular documents, document types, or documents added after a date. The
filter is enforced in the vector search and in the lexical search, so a filtered
query cannot return an excluded document by either path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class MetadataFilter:
    filenames: list[str] = field(default_factory=list)
    doc_types: list[str] = field(default_factory=list)
    indexed_after: str | None = None  # ISO date or datetime

    def is_empty(self) -> bool:
        return not (self.filenames or self.doc_types or self.indexed_after)

    def matches(self, payload: dict[str, Any]) -> bool:
        """Apply the same rules the vector store applies, for the lexical path."""
        if self.filenames and payload.get("filename") not in set(self.filenames):
            return False
        if self.doc_types and (payload.get("doc_type") or "").lower() not in {t.lower() for t in self.doc_types}:
            return False
        if self.indexed_after:
            indexed = payload.get("indexed_at") or ""
            if not indexed or indexed < self.indexed_after:
                return False
        return True

    def as_dict(self) -> dict[str, Any]:
        return {
            "filenames": self.filenames,
            "doc_types": self.doc_types,
            "indexed_after": self.indexed_after,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "MetadataFilter":
        if not data:
            return cls()
        return cls(
            filenames=list(data.get("filenames") or []),
            doc_types=list(data.get("doc_types") or []),
            indexed_after=data.get("indexed_after"),
        )


def doc_type_for(filename: str) -> str:
    lowered = filename.lower()
    if lowered.endswith(".pdf"):
        return "pdf"
    if lowered.endswith((".md", ".markdown")):
        return "markdown"
    if lowered.endswith(".txt"):
        return "text"
    return "other"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
