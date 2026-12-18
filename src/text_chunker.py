"""Structure-aware chunking that preserves paragraph and record boundaries."""

from __future__ import annotations

import re
from typing import Any

from src.document_loader import document_from_text
from src.document_structures import DocumentBlock, DocumentChunk, ExtractedDocument


_SENTENCE_GAP = re.compile(r"(?<=[.!?])\s+")


def _sentences(text: str) -> list[str]:
    sentences = []
    start = 0
    for match in _SENTENCE_GAP.finditer(text):
        boundary = match.start()
        if (
            text[boundary - 1] == "."
            and re.search(r"(?:^|\s)\d+$", text[:boundary - 1])
        ):
            continue
        next_character = text[match.end():match.end() + 1]
        if next_character and (
            next_character.isupper()
            or next_character.isdigit()
            or next_character in "\"'([{"
        ):
            sentence = text[start:boundary].strip()
            if sentence:
                sentences.append(sentence)
            start = match.end()

    remainder = text[start:].strip()
    if remainder:
        sentences.append(remainder)
    return sentences or [text.strip()]


def _context_prefix(block: DocumentBlock) -> str:
    parts = []
    if block.heading_path:
        parts.append("Section: " + " > ".join(block.heading_path))
    if block.column_headers:
        labels = ", ".join(header or f"column {index + 1}"
                           for index, header in enumerate(block.column_headers))
        parts.append("Table columns: " + labels)
    return "\n".join(parts)


def _metadata(
    document: ExtractedDocument,
    blocks: list[DocumentBlock],
) -> dict[str, Any]:
    paragraph_positions = sorted({
        block.paragraph_index
        for block in blocks
        if block.paragraph_index is not None
    })
    row_positions = sorted({
        block.row_index for block in blocks if block.row_index is not None
    })
    first = blocks[0]
    return {
        "source_document": document.source_document,
        "page": first.page,
        "section": first.section,
        "heading_path": list(first.heading_path),
        "block_indices": [block.block_index for block in blocks],
        "block_types": list(dict.fromkeys(block.kind for block in blocks)),
        "paragraph_positions": paragraph_positions,
        "paragraph_start": paragraph_positions[0] if paragraph_positions else None,
        "paragraph_end": paragraph_positions[-1] if paragraph_positions else None,
        "table_index": first.table_index,
        "row_positions": row_positions,
        "row_start": row_positions[0] if row_positions else None,
        "row_end": row_positions[-1] if row_positions else None,
        "column_headers": list(first.column_headers),
        "cell_values": [list(block.cell_values) for block in blocks if block.cell_values],
    }


def _make_chunk(
    document: ExtractedDocument,
    text: str,
    blocks: list[DocumentBlock],
) -> DocumentChunk:
    context = _context_prefix(blocks[0])
    embedding_text = f"{context}\n{text}" if context else text
    return DocumentChunk(
        text=text,
        embedding_text=embedding_text,
        metadata=_metadata(document, blocks),
    )


def _chunk_paragraph(
    document: ExtractedDocument,
    block: DocumentBlock,
    chunk_size: int,
    overlap: int,
) -> list[DocumentChunk]:
    sentences = _sentences(block.text)
    chunks: list[DocumentChunk] = []
    current: list[str] = []

    def emit(units: list[str]) -> None:
        if units:
            chunks.append(_make_chunk(document, " ".join(units), [block]))

    for sentence in sentences:
        proposed = " ".join([*current, sentence])
        if current and len(proposed) > chunk_size:
            emit(current)
            remaining = chunk_size - len(sentence)
            context: list[str] = []
            context_length = 0
            if overlap > 0 and remaining > 0:
                for previous in reversed(current):
                    added_length = len(previous) + (1 if context else 0)
                    if context_length + added_length > overlap:
                        break
                    if context_length + added_length > remaining:
                        break
                    context.insert(0, previous)
                    context_length += added_length
            current = [*context, sentence]
        else:
            current.append(sentence)

    emit(current)
    return chunks


def _chunk_records(
    document: ExtractedDocument,
    blocks: list[DocumentBlock],
    chunk_size: int,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    current_blocks: list[DocumentBlock] = []
    separator = "\n" if blocks and blocks[0].kind in {"list_item", "table_row"} else "\n\n"

    def emit() -> None:
        if current_blocks:
            chunks.append(
                _make_chunk(
                    document,
                    separator.join(block.text for block in current_blocks),
                    list(current_blocks),
                )
            )
            current_blocks.clear()

    for block in blocks:
        candidate = separator.join(
            [item.text for item in current_blocks] + [block.text]
        )
        if current_blocks and len(candidate) > chunk_size:
            emit()
        current_blocks.append(block)
    emit()
    return chunks


def split_document(
    document: ExtractedDocument,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[DocumentChunk]:
    """Split an extracted document without crossing paragraph, page, or table boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks = []
    blocks = document.blocks
    index = 0
    while index < len(blocks):
        block = blocks[index]
        if block.kind in {"heading", "table_header"} or not block.text.strip():
            index += 1
            continue

        if block.kind in {"list_item", "table_row"}:
            group = [block]
            index += 1
            while index < len(blocks):
                following = blocks[index]
                same_group = (
                    following.kind == block.kind
                    and following.page == block.page
                    and following.heading_path == block.heading_path
                    and (
                        block.kind != "table_row"
                        or following.table_index == block.table_index
                    )
                )
                if not same_group:
                    break
                group.append(following)
                index += 1
            chunks.extend(_chunk_records(document, group, chunk_size))
            continue

        chunks.extend(_chunk_paragraph(document, block, chunk_size, overlap))
        index += 1
    return chunks


def split_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Backward-compatible plain-text API using structure-aware paragraph chunks."""
    document = document_from_text(text)
    return [
        chunk.text
        for chunk in split_document(document, chunk_size=chunk_size, overlap=overlap)
    ]
