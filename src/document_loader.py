"""Extract supported documents into ordered, structure-aware blocks."""

from __future__ import annotations

import csv
import re
from io import BytesIO, StringIO
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from src.document_structures import DocumentBlock, ExtractedDocument


_LIST_ITEM = re.compile(r"^(?:[-*+]|\d+[.)])\s+\S")
_MARKDOWN_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_DOCX_HEADING = re.compile(r"^heading\s+(\d+)\b", re.IGNORECASE)


def _clean_line(value: str) -> str:
    return " ".join(value.split())


def _join_wrapped_lines(lines: list[str]) -> str:
    if not lines:
        return ""
    result = lines[0]
    for line in lines[1:]:
        if result.endswith("-") and line[:1].islower():
            result = result[:-1] + line
        else:
            result += " " + line
    return result.strip()


def _heading_info(line: str, next_line: str) -> tuple[str, int] | None:
    markdown = _MARKDOWN_HEADING.match(line)
    if markdown:
        return markdown.group(2).strip(), len(markdown.group(1))
    if _LIST_ITEM.match(line):
        return None

    letters = [character for character in line if character.isalpha()]
    if (
        letters
        and len(line) <= 120
        and len(line.split()) <= 12
        and not line.endswith((".", "!", "?", ":", ";", ","))
    ):
        if all(character.isupper() for character in letters):
            return line, 1
        if (
            next_line
            and (next_line[0].isupper() or _LIST_ITEM.match(next_line))
            and line[0].isupper()
            and not line.isupper()
            and len(line.split()) <= 8
        ):
            return line, 1
    return None


def _append_block(
    blocks: list[DocumentBlock],
    *,
    text: str,
    kind: str,
    heading_path: list[str],
    page: int | None,
    paragraph_index: int | None = None,
    table_index: int | None = None,
    row_index: int | None = None,
    column_headers: tuple[str, ...] = (),
    cell_values: tuple[str, ...] = (),
) -> None:
    blocks.append(
        DocumentBlock(
            text=text,
            kind=kind,
            block_index=len(blocks),
            page=page,
            section=heading_path[-1] if heading_path else None,
            heading_path=tuple(heading_path),
            paragraph_index=paragraph_index,
            table_index=table_index,
            row_index=row_index,
            column_headers=column_headers,
            cell_values=cell_values,
        )
    )


def _parse_linear_text(
    text: str,
    *,
    blocks: list[DocumentBlock],
    heading_path: list[str],
    title_seen: list[bool],
    paragraph_counter: list[int],
    page: int | None = None,
) -> None:
    lines = [_clean_line(line) for line in text.splitlines()]
    next_nonempty = [""] * len(lines)
    following = ""
    for index in range(len(lines) - 1, -1, -1):
        next_nonempty[index] = following
        if lines[index]:
            following = lines[index]
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        if not paragraph_lines:
            return
        paragraph_counter[0] += 1
        _append_block(
            blocks,
            text=_join_wrapped_lines(paragraph_lines),
            kind="list_item" if _LIST_ITEM.match(paragraph_lines[0]) else "paragraph",
            heading_path=heading_path,
            page=page,
            paragraph_index=paragraph_counter[0],
        )
        paragraph_lines.clear()

    for index, line in enumerate(lines):
        if not line:
            flush_paragraph()
            continue

        heading = _heading_info(line, next_nonempty[index])
        if heading:
            flush_paragraph()
            title, level = heading
            markdown = _MARKDOWN_HEADING.match(line) is not None
            letters = [character for character in title if character.isalpha()]
            all_caps = bool(letters) and all(
                character.isupper() for character in letters
            )
            if not markdown:
                if title_seen[0]:
                    level = 2
                elif not blocks and all_caps:
                    title_seen[0] = True
            level = max(1, min(level, len(heading_path) + 1))
            del heading_path[level - 1:]
            heading_path.append(title)
            _append_block(
                blocks,
                text=title,
                kind="heading",
                heading_path=heading_path,
                page=page,
            )
            continue

        if _LIST_ITEM.match(line):
            flush_paragraph()
        paragraph_lines.append(line)

    flush_paragraph()


def document_from_text(text: str, source_document: str = "") -> ExtractedDocument:
    """Create structured blocks from plain text for the backward-compatible chunk API."""
    blocks: list[DocumentBlock] = []
    heading_path: list[str] = []
    title_seen = [False]
    paragraph_counter = [0]
    _parse_linear_text(
        text,
        blocks=blocks,
        heading_path=heading_path,
        title_seen=title_seen,
        paragraph_counter=paragraph_counter,
    )
    return ExtractedDocument(source_document=source_document, blocks=tuple(blocks))


def _format_record(headers: tuple[str, ...], values: tuple[str, ...]) -> str:
    fields = []
    for index, value in enumerate(values):
        header = headers[index] if index < len(headers) else ""
        label = header or f"column_{index + 1}"
        fields.append(f"{label}: {value}")
    return " ; ".join(fields) + "."


def _extract_docx(filename: str, file_bytes: bytes) -> ExtractedDocument:
    document = Document(BytesIO(file_bytes))
    blocks: list[DocumentBlock] = []
    heading_path: list[str] = []
    paragraph_index = 0
    table_index = 0
    has_document_title = False

    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = Paragraph(child, document)
            text = _clean_line(paragraph.text)
            if not text:
                continue
            style_name = paragraph.style.name if paragraph.style else ""
            heading = _DOCX_HEADING.match(style_name)
            if style_name.casefold() == "title":
                level = 1
                has_document_title = True
            elif heading:
                level = max(1, int(heading.group(1)))
                if has_document_title:
                    level += 1
            else:
                level = None

            if level is not None:
                level = min(level, len(heading_path) + 1)
                del heading_path[level - 1:]
                heading_path.append(text)
                _append_block(
                    blocks,
                    text=text,
                    kind="heading",
                    heading_path=heading_path,
                    page=None,
                )
            else:
                paragraph_index += 1
                _append_block(
                    blocks,
                    text=text,
                    kind="paragraph",
                    heading_path=heading_path,
                    page=None,
                    paragraph_index=paragraph_index,
                )
            continue

        if child.tag != qn("w:tbl"):
            continue

        table = Table(child, document)
        rows = [
            tuple(_clean_line(cell.text) for cell in row.cells)
            for row in table.rows
        ]
        if not rows:
            continue

        headers = rows[0]
        _append_block(
            blocks,
            text="Table headers: " + " | ".join(headers),
            kind="table_header",
            heading_path=heading_path,
            page=None,
            table_index=table_index,
            column_headers=headers,
        )
        for row_index, values in enumerate(rows[1:], start=1):
            _append_block(
                blocks,
                text=_format_record(headers, values),
                kind="table_row",
                heading_path=heading_path,
                page=None,
                table_index=table_index,
                row_index=row_index,
                column_headers=headers,
                cell_values=values,
            )
        table_index += 1

    return ExtractedDocument(filename, tuple(blocks))


def _extract_csv(filename: str, file_bytes: bytes) -> ExtractedDocument:
    content = file_bytes.decode("utf-8-sig", errors="replace")
    rows = [
        tuple(_clean_line(cell) for cell in row)
        for row in csv.reader(StringIO(content))
    ]
    rows = [row for row in rows if any(cell for cell in row)]
    if not rows:
        return ExtractedDocument(filename, ())

    headers = rows[0]
    blocks = [
        DocumentBlock(
            text="CSV headers: " + " | ".join(headers),
            kind="table_header",
            block_index=0,
            table_index=0,
            column_headers=headers,
        )
    ]
    for row_index, values in enumerate(rows[1:], start=1):
        blocks.append(
            DocumentBlock(
                text=_format_record(headers, values),
                kind="table_row",
                block_index=len(blocks),
                table_index=0,
                row_index=row_index,
                column_headers=headers,
                cell_values=values,
            )
        )
    return ExtractedDocument(filename, tuple(blocks))


def extract_document(filename: str, file_bytes: bytes) -> ExtractedDocument:
    """Extract a supported file while retaining its available structure and location."""
    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        reader = PdfReader(BytesIO(file_bytes))
        blocks: list[DocumentBlock] = []
        heading_path: list[str] = []
        title_seen = [False]
        paragraph_counter = [0]
        for page_number, page in enumerate(reader.pages, start=1):
            _parse_linear_text(
                page.extract_text() or "",
                blocks=blocks,
                heading_path=heading_path,
                title_seen=title_seen,
                paragraph_counter=paragraph_counter,
                page=page_number,
            )
        return ExtractedDocument(filename, tuple(blocks))
    if extension == ".docx":
        return _extract_docx(filename, file_bytes)
    if extension == ".txt":
        return document_from_text(
            file_bytes.decode("utf-8-sig", errors="replace"),
            source_document=filename,
        )
    if extension == ".csv":
        return _extract_csv(filename, file_bytes)
    raise ValueError(f"Unsupported file type: {extension}")


def extract_text(filename: str, file_bytes: bytes) -> str:
    """Return a flattened text view for callers using the legacy API."""
    return extract_document(filename, file_bytes).text
