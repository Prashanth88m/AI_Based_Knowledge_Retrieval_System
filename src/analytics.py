import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path(__file__).resolve().parent.parent / "knowledge_base.db"


def initialize_analytics_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                processing_status TEXT,
                confidence_score REAL,
                confidence_level TEXT,
                sources TEXT
            )
        """)
        conn.commit()


def log_query(response):
    generation = response.response_generation

    confidence_score = response.answer_confidence
    confidence_level = (
        generation.confidence_level if generation is not None else "unavailable"
    )

    sources = [
        source.to_dict() for source in response.sources
    ]

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO query_logs
            (query, timestamp, processing_status, confidence_score,
             confidence_level, sources)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            response.original_query,
            datetime.now(timezone.utc).isoformat(),
            response.processing_status,
            confidence_score,
            confidence_level,
            json.dumps(sources)
        ))
        conn.commit()


def get_analytics_summary():
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("""
            SELECT
                COUNT(*),
                SUM(CASE WHEN processing_status = 'low_confidence' THEN 1 ELSE 0 END),
                AVG(confidence_score)
            FROM query_logs
        """).fetchone()

    return {
        "total_queries": row[0] or 0,
        "low_confidence_queries": row[1] or 0,
        "average_confidence": row[2]
    }


def get_knowledge_gaps(limit=10):
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("""
            SELECT query, COUNT(*) AS occurrences
            FROM query_logs
            WHERE processing_status = 'low_confidence'
               OR confidence_score IS NULL
            GROUP BY LOWER(TRIM(query))
            ORDER BY occurrences DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [
        {"query": row[0], "occurrences": row[1]}
        for row in rows
    ]
