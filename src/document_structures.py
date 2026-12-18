"""Shared data structures for extracted documents and structure-aware chunks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DocumentBlock:
    """An ordered paragraph, heading, list item, or table record."""

    text: str
    kind: str
    block_index: int
    page: int | None = None
    section: str | None = None
    heading_path: tuple[str, ...] = ()
    paragraph_index: int | None = None
    table_index: int | None = None
    row_index: int | None = None
    column_headers: tuple[str, ...] = ()
    cell_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractedDocument:
    """A source document represented as ordered structural blocks."""

    source_document: str
    blocks: tuple[DocumentBlock, ...]

    @property
    def text(self) -> str:
        return "\n\n".join(block.text for block in self.blocks if block.text).strip()


@dataclass(frozen=True)
class DocumentChunk:
    """Chunk text, its embedding context, and source-location metadata."""

    text: str
    embedding_text: str
    metadata: dict[str, Any]
