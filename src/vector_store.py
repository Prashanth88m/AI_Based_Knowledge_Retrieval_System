
import json
import math
import sqlite3
from pathlib import Path
from uuid import uuid4

from sentence_transformers import SentenceTransformer


# Store the database in the main project folder
DB_PATH = Path(__file__).resolve().parent.parent / "knowledge_base.db"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_model = None


def _get_connection():
    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS knowledge_chunks (
            id TEXT PRIMARY KEY,
            source TEXT,
            chunk_index INTEGER,
            content TEXT,
            embedding TEXT
        )
    """)

    connection.commit()
    return connection


def _get_model():
    global _model

    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)

    return _model


def add_chunks(chunks: list[str], source_name: str) -> None:
    if not chunks:
        return

    model = _get_model()

    embeddings = model.encode(
        chunks,
        normalize_embeddings=True
    ).tolist()

    records = []

    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        records.append((
            str(uuid4()),
            source_name,
            i,
            chunk,
            json.dumps(embedding)
        ))

    connection = _get_connection()
    try:
        # Re-ingesting a file replaces its previous indexed version. The original
        # schema has no source/chunk uniqueness constraint, so without this step a
        # repeated upload creates duplicate UUID records and duplicate search hits.
        connection.execute(
            "DELETE FROM knowledge_chunks WHERE source = ?",
            (source_name,),
        )
        connection.executemany("""
            INSERT INTO knowledge_chunks
            (id, source, chunk_index, content, embedding)
            VALUES (?, ?, ?, ?, ?)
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
        rows = connection.execute("""
            SELECT id, content, source, chunk_index, embedding
            FROM knowledge_chunks
        """).fetchall()
    finally:
        connection.close()

    if not rows:
        return []

    query_embedding = _get_model().encode(
        [query],
        normalize_embeddings=True
    )[0].tolist()

    results = []

    for chunk_id, content, source, chunk_index, stored_embedding in rows:
        embedding = json.loads(stored_embedding)

        dot_product = math.fsum(
            a * b for a, b in zip(query_embedding, embedding)
        )

        norm_a = math.sqrt(math.fsum(a * a for a in query_embedding))
        norm_b = math.sqrt(math.fsum(b * b for b in embedding))

        similarity = dot_product / (norm_a * norm_b) if norm_a and norm_b else 0.0

        results.append({
            "chunk_id": chunk_id,
            "text": content,
            "source": source or "Unknown",
            "chunk_index": chunk_index,
            "distance": float(1.0 - similarity)
        })

    results.sort(key=lambda item: item["distance"])

    if top_k is None:
        return results

    return results[:max(0, top_k)]
