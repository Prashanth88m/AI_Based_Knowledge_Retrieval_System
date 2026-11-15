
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

    with _get_connection() as connection:
        connection.executemany("""
            INSERT INTO knowledge_chunks
            (id, source, chunk_index, content, embedding)
            VALUES (?, ?, ?, ?, ?)
        """, records)


def search_chunks(query: str, top_k: int = 3) -> list[dict]:
    with _get_connection() as connection:
        rows = connection.execute("""
            SELECT content, source, embedding
            FROM knowledge_chunks
        """).fetchall()

    if not rows:
        return []

    query_embedding = _get_model().encode(
        [query],
        normalize_embeddings=True
    )[0].tolist()

    results = []

    for content, source, stored_embedding in rows:
        embedding = json.loads(stored_embedding)

        dot_product = math.fsum(
            a * b for a, b in zip(query_embedding, embedding)
        )

        norm_a = math.sqrt(math.fsum(a * a for a in query_embedding))
        norm_b = math.sqrt(math.fsum(b * b for b in embedding))

        similarity = dot_product / (norm_a * norm_b) if norm_a and norm_b else 0.0

        results.append({
            "text": content,
            "source": source or "Unknown",
            "distance": float(1.0 - similarity)
        })

    results.sort(key=lambda item: item["distance"])

    return results[:max(0, top_k)]
