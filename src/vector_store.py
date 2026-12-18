
import json
import math
import sqlite3
from pathlib import Path
from typing import Sequence
from uuid import uuid4

from sentence_transformers import SentenceTransformer

from src.document_structures import DocumentChunk


# Store the database in the main project folder
DB_PATH = Path(__file__).resolve().parent.parent / "knowledge_base.db"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LEGACY_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_model = None


def _get_connection():
    connection = sqlite3.connect(DB_PATH)

    connection.execute(f"""
        CREATE TABLE IF NOT EXISTS knowledge_chunks (
            id TEXT PRIMARY KEY,
            source TEXT,
            chunk_index INTEGER,
            content TEXT,
            embedding TEXT,
            metadata TEXT NOT NULL DEFAULT '{{}}',
            embedding_model TEXT NOT NULL DEFAULT '{MODEL_NAME}'
        )
    """)

    connection.commit()
    return connection


def _get_model():
    global _model

    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)

    return _model


def _ensure_metadata_schema(connection: sqlite3.Connection) -> None:
    columns = {
        row[1] for row in connection.execute("PRAGMA table_info(knowledge_chunks)")
    }
    if "metadata" not in columns:
        connection.execute(
            "ALTER TABLE knowledge_chunks "
            "ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'"
        )
    if "embedding_model" not in columns:
        connection.execute(
            "ALTER TABLE knowledge_chunks "
            f"ADD COLUMN embedding_model TEXT NOT NULL DEFAULT '{LEGACY_EMBEDDING_MODEL}'"
        )
    connection.execute(
        "UPDATE knowledge_chunks SET embedding_model = ? "
        "WHERE embedding_model IS NULL OR embedding_model = ''",
        (LEGACY_EMBEDDING_MODEL,),
    )


def add_chunks(chunks: Sequence[str | DocumentChunk], source_name: str) -> None:
    if not chunks:
        return

    contents = []
    embedding_texts = []
    metadata_values = []
    for chunk in chunks:
        if isinstance(chunk, DocumentChunk):
            contents.append(chunk.text)
            embedding_texts.append(chunk.embedding_text)
            metadata = dict(chunk.metadata)
            metadata["source_document"] = source_name
            metadata_values.append(metadata)
        else:
            content = str(chunk)
            contents.append(content)
            embedding_texts.append(content)
            metadata_values.append({"source_document": source_name})

    model = _get_model()

    embeddings = model.encode(
        embedding_texts,
        normalize_embeddings=True
    ).tolist()

    records = []

    for i, (content, metadata, embedding) in enumerate(
        zip(contents, metadata_values, embeddings)
    ):
        records.append((
            str(uuid4()),
            source_name,
            i,
            content,
            json.dumps(embedding),
            json.dumps(metadata, ensure_ascii=False),
            MODEL_NAME,
        ))

    connection = _get_connection()
    try:
        _ensure_metadata_schema(connection)
        # Re-ingesting a file replaces its previous indexed version. The original
        # schema has no source/chunk uniqueness constraint, so without this step a
        # repeated upload creates duplicate UUID records and duplicate search hits.
        connection.execute(
            "DELETE FROM knowledge_chunks WHERE source = ?",
            (source_name,),
        )
        connection.executemany("""
            INSERT INTO knowledge_chunks
            (id, source, chunk_index, content, embedding, metadata, embedding_model)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, records)
        connection.commit()
    finally:
        connection.close()


def get_knowledge_base_overview() -> list[dict]:
    """Return indexed source names and their chunk counts for the UI."""
    connection = _get_connection()
    try:
        rows = connection.execute("""
            SELECT source, COUNT(*) AS chunk_count
            FROM knowledge_chunks
            GROUP BY source
            ORDER BY source COLLATE NOCASE
        """).fetchall()
    finally:
        connection.close()

    return [
        {"source": source or "Unknown", "chunk_count": int(chunk_count)}
        for source, chunk_count in rows
    ]


def clear_knowledge_base() -> None:
    """Remove all indexed chunks after the UI receives explicit confirmation."""
    connection = _get_connection()
    try:
        connection.execute("DELETE FROM knowledge_chunks")
        connection.commit()
    finally:
        connection.close()


def search_chunks(query: str, top_k: int | None = 3) -> list[dict]:
    """Return chunks in ascending cosine-distance order.

    ``top_k=None`` is used by the Retrieval Agent so it can deduplicate and apply
    its relevance threshold before selecting its own requested number of results.
    """
    connection = _get_connection()
    try:
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(knowledge_chunks)")
        }
        selected = ["id", "content", "source", "chunk_index", "embedding"]
        if "metadata" in columns:
            selected.append("metadata")
        if "embedding_model" in columns:
            selected.append("embedding_model")
        rows = connection.execute(
            f"SELECT {', '.join(selected)} FROM knowledge_chunks"
        ).fetchall()
    finally:
        connection.close()

    if not rows:
        return []

    has_metadata = "metadata" in columns
    has_embedding_model = "embedding_model" in columns
    if not has_embedding_model and MODEL_NAME != LEGACY_EMBEDDING_MODEL:
        raise RuntimeError(
            "The knowledge base has legacy embeddings without model metadata; "
            "the configured embedding model changed, so reindexing is required "
            "before retrieval."
        )

    compatible_rows = []
    for row in rows:
        embedding_model = (
            row[5 + int(has_metadata)] if has_embedding_model
            else LEGACY_EMBEDDING_MODEL
        )
        if embedding_model == MODEL_NAME:
            compatible_rows.append(row)
    if rows and not compatible_rows:
        raise RuntimeError(
            "The knowledge base contains embeddings for a different model. "
            "Reindex documents with the configured model before retrieval."
        )

    query_embedding = _get_model().encode(
        [query],
        normalize_embeddings=True
    )[0].tolist()

    results = []

    for row in compatible_rows:
        chunk_id, content, source, chunk_index, stored_embedding = row[:5]
        raw_metadata = row[5] if has_metadata else None

        embedding = json.loads(stored_embedding)
        if len(embedding) != len(query_embedding):
            raise ValueError(
                f"Stored embedding dimension mismatch for chunk {chunk_id}: "
                f"expected {len(query_embedding)}, got {len(embedding)}."
            )

        dot_product = math.fsum(
            a * b for a, b in zip(query_embedding, embedding)
        )

        norm_a = math.sqrt(math.fsum(a * a for a in query_embedding))
        norm_b = math.sqrt(math.fsum(b * b for b in embedding))

        similarity = dot_product / (norm_a * norm_b) if norm_a and norm_b else 0.0

        metadata = json.loads(raw_metadata or "{}") if has_metadata else {}
        if not isinstance(metadata, dict):
            raise ValueError(f"Invalid document metadata for chunk {chunk_id}.")
        heading_path = metadata.get("heading_path")
        section = metadata.get("section")
        if not section and isinstance(heading_path, list) and heading_path:
            section = heading_path[-1]
        content_text = str(content or "")
        retrieved_text = content_text
        if (
            isinstance(section, str)
            and section.strip()
            and section.casefold()
            not in {
                line.strip().casefold()
                for line in content_text.splitlines()
            }
        ):
            retrieved_text = f"{section} {content_text}"

        results.append({
            "chunk_id": chunk_id,
            "text": retrieved_text,
            "source": source or "Unknown",
            "chunk_index": chunk_index,
            "distance": float(1.0 - similarity),
            "page": metadata.get("page"),
            "section": section,
            "metadata": metadata,
        })

    results.sort(key=lambda item: item["distance"])

    if top_k is None:
        return results

    return results[:max(0, top_k)]
