import json
import re
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ANALYTICS_DB_PATH = Path(__file__).resolve().parent.parent / "analytics.db"
DB_PATH = ANALYTICS_DB_PATH  # Backwards compatibility alias

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "what", "when",
    "where", "which", "who", "how", "why", "are", "was", "were", "have",
    "has", "had", "does", "did", "can", "could", "would", "should", "into",
    "about", "explain", "tell", "give", "show", "list", "between", "difference",
    "steps", "your", "their", "them", "they", "more", "some", "also", "used",
    "using", "types", "type", "key", "points", "summary", "summarize",
}

_CLARIFICATION_STATUSES = (
    "clarification_required",
    "clarification_needed",
    "needs_clarification",
)


def _connect():
    conn = sqlite3.connect(ANALYTICS_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_analytics_db():
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                normalized_query TEXT,
                timestamp TEXT NOT NULL,
                query_type TEXT DEFAULT 'unknown',
                domain TEXT DEFAULT 'Unmatched',
                processing_status TEXT,
                confidence_score REAL,
                confidence_level TEXT,
                generation_mode TEXT,
                top_relevance REAL,
                needs_clarification INTEGER DEFAULT 0,
                source_count INTEGER DEFAULT 0,
                source_documents TEXT DEFAULT '[]',
                sources TEXT DEFAULT '[]'
            )
        """)

        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(query_logs)").fetchall()
        }
        migrations = {
            "normalized_query": "TEXT",
            "query_type": "TEXT DEFAULT 'unknown'",
            "domain": "TEXT DEFAULT 'Unmatched'",
            "generation_mode": "TEXT",
            "top_relevance": "REAL",
            "needs_clarification": "INTEGER DEFAULT 0",
            "source_count": "INTEGER DEFAULT 0",
            "source_documents": "TEXT DEFAULT '[]'",
        }
        for col, col_type in migrations.items():
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE query_logs ADD COLUMN {col} {col_type}")

        conn.commit()


def _extract_source_dicts(response):
    raw_sources = getattr(response, "sources", None) or []
    result = []
    for source in raw_sources:
        if hasattr(source, "to_dict"):
            result.append(source.to_dict())
        elif isinstance(source, dict):
            result.append(source)
    return result


def log_query(response):
    initialize_analytics_db()
    generation = getattr(response, "response_generation", None)
    query_understanding = getattr(response, "query_understanding", None)
    clarification = getattr(response, "clarification", None)

    query_text = (getattr(response, "original_query", "") or "").strip()
    normalized_query = re.sub(r"\s+", " ", query_text.lower())

    status = getattr(response, "processing_status", None) or "unknown"
    confidence_score = getattr(response, "answer_confidence", None)
    confidence_level = (
        getattr(generation, "confidence_level", None)
        if generation is not None
        else getattr(response, "confidence_level", None)
    ) or "unavailable"
    generation_mode = (
        getattr(generation, "generation_mode", None)
        if generation is not None
        else getattr(response, "generation_mode", None)
    ) or "none"

    query_type = (
        getattr(query_understanding, "query_type", None)
        or getattr(response, "query_type", None)
        or "unknown"
    )

    needs_clarification = int(
        bool(
            getattr(response, "needs_clarification", False)
            or status in _CLARIFICATION_STATUSES
            or (clarification is not None and getattr(clarification, "needs_clarification", False))
        )
    )

    sources = _extract_source_dicts(response)
    doc_names = sorted({
        str(
            s.get("source_document")
            or s.get("source")
            or s.get("filename")
            or ""
        ).strip()
        for s in sources
        if (s.get("source_document") or s.get("source") or s.get("filename"))
    })
    domain = ", ".join(doc_names) if doc_names else "Unmatched"

    relevance_scores = [
        float(s["relevance_score"])
        for s in sources
        if isinstance(s.get("relevance_score"), (int, float))
    ]
    top_relevance = max(relevance_scores) if relevance_scores else None

    with _connect() as conn:
        conn.execute("""
            INSERT INTO query_logs (
                query, normalized_query, timestamp, query_type, domain,
                processing_status, confidence_score, confidence_level,
                generation_mode, top_relevance, needs_clarification,
                source_count, source_documents, sources
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            query_text,
            normalized_query,
            datetime.now(timezone.utc).isoformat(),
            str(query_type).lower(),
            domain,
            status,
            confidence_score,
            str(confidence_level).lower(),
            generation_mode,
            top_relevance,
            needs_clarification,
            len(sources),
            json.dumps(doc_names),
            json.dumps(sources),
        ))
        conn.commit()


def _build_where(domain=None, query_type=None, confidence_level=None, status=None, days=None):
    clauses = []
    params = []

    if domain and domain.lower() != "all":
        clauses.append("LOWER(domain) LIKE ?")
        params.append(f"%{domain.strip().lower()}%")
    if query_type and query_type.lower() != "all":
        clauses.append("LOWER(query_type) = ?")
        params.append(query_type.strip().lower())
    if confidence_level and confidence_level.lower() != "all":
        clauses.append("LOWER(confidence_level) = ?")
        params.append(confidence_level.strip().lower())
    if status and status.lower() != "all":
        clauses.append("LOWER(processing_status) = ?")
        params.append(status.strip().lower())
    if days and int(days) > 0:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=int(days))).isoformat()
        clauses.append("timestamp >= ?")
        params.append(cutoff)

    sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return sql, params


def get_analytics_summary(domain=None, query_type=None, confidence_level=None, status=None, days=None):
    initialize_analytics_db()
    where_sql, params = _build_where(domain, query_type, confidence_level, status, days)

    with _connect() as conn:
        row = conn.execute(f"""
            SELECT
                COUNT(*) AS total_queries,
                SUM(CASE WHEN processing_status IN ('low_confidence', 'insufficient_evidence', 'no_results', 'no_evidence')
                          OR LOWER(confidence_level) = 'low' THEN 1 ELSE 0 END) AS low_confidence_queries,
                SUM(CASE WHEN processing_status IN ('insufficient_evidence', 'no_results', 'no_evidence')
                          OR (source_count = 0 AND processing_status NOT IN ('clarification_required', 'clarification_needed', 'needs_clarification', 'error'))
                         THEN 1 ELSE 0 END) AS unanswered_queries,
                SUM(CASE WHEN needs_clarification = 1
                          OR processing_status IN ('clarification_required', 'clarification_needed', 'needs_clarification')
                         THEN 1 ELSE 0 END) AS clarification_queries,
                AVG(confidence_score) AS average_confidence,
                AVG(top_relevance) AS avg_top_relevance
            FROM query_logs
            {where_sql}
        """, params).fetchone()

        by_type = conn.execute(f"""
            SELECT COALESCE(query_type, 'unknown') AS label, COUNT(*) AS count
            FROM query_logs {where_sql}
            GROUP BY label ORDER BY count DESC
        """, params).fetchall()

        by_confidence = conn.execute(f"""
            SELECT COALESCE(confidence_level, 'unavailable') AS label, COUNT(*) AS count
            FROM query_logs {where_sql}
            GROUP BY label ORDER BY count DESC
        """, params).fetchall()

        by_status = conn.execute(f"""
            SELECT COALESCE(processing_status, 'unknown') AS label, COUNT(*) AS count
            FROM query_logs {where_sql}
            GROUP BY label ORDER BY count DESC
        """, params).fetchall()

        top_domains = conn.execute(f"""
            SELECT COALESCE(domain, 'Unmatched') AS label, COUNT(*) AS count,
                   AVG(confidence_score) AS avg_confidence
            FROM query_logs {where_sql}
            GROUP BY label ORDER BY count DESC LIMIT 8
        """, params).fetchall()

        trend = conn.execute(f"""
            SELECT SUBSTR(timestamp, 1, 10) AS date,
                   COUNT(*) AS queries,
                   AVG(confidence_score) AS avg_confidence
            FROM query_logs {where_sql}
            GROUP BY date ORDER BY date DESC LIMIT 14
        """, params).fetchall()

        all_types = [r[0] for r in conn.execute("SELECT DISTINCT COALESCE(query_type, 'unknown') FROM query_logs ORDER BY 1")]
        all_levels = [r[0] for r in conn.execute("SELECT DISTINCT COALESCE(confidence_level, 'unavailable') FROM query_logs ORDER BY 1")]
        all_statuses = [r[0] for r in conn.execute("SELECT DISTINCT COALESCE(processing_status, 'unknown') FROM query_logs ORDER BY 1")]
        all_domains = [r[0] for r in conn.execute("SELECT DISTINCT COALESCE(domain, 'Unmatched') FROM query_logs ORDER BY 1")]

    return {
        "total_queries": row["total_queries"] or 0,
        "low_confidence_queries": row["low_confidence_queries"] or 0,
        "unanswered_queries": row["unanswered_queries"] or 0,
        "clarification_queries": row["clarification_queries"] or 0,
        "average_confidence": round(row["average_confidence"], 4) if row["average_confidence"] is not None else None,
        "avg_top_relevance": round(row["avg_top_relevance"], 4) if row["avg_top_relevance"] is not None else None,
        "by_query_type": [dict(r) for r in by_type],
        "by_confidence_level": [dict(r) for r in by_confidence],
        "by_status": [dict(r) for r in by_status],
        "top_domains": [
            {
                "label": r["label"],
                "count": r["count"],
                "avg_confidence": round(r["avg_confidence"], 4) if r["avg_confidence"] is not None else None,
            }
            for r in top_domains
        ],
        "confidence_trend": [
            {
                "date": r["date"],
                "queries": r["queries"],
                "avg_confidence": round(r["avg_confidence"], 4) if r["avg_confidence"] is not None else None,
            }
            for r in reversed(trend)
        ],
        "available_filters": {
            "query_types": all_types,
            "confidence_levels": all_levels,
            "statuses": all_statuses,
            "domains": all_domains,
        },
    }


def get_knowledge_gaps(limit=10, domain=None, query_type=None, confidence_level=None, status=None, days=None):
    initialize_analytics_db()
    where_sql, params = _build_where(domain, query_type, confidence_level, status, days)
    gap_condition = (
        "(processing_status IN ('low_confidence', 'insufficient_evidence', 'no_results', 'no_evidence') "
        "OR (confidence_score IS NOT NULL AND confidence_score < 0.35) "
        "OR (source_count = 0 AND processing_status NOT IN ('clarification_required', 'clarification_needed', 'needs_clarification', 'error')))"
    )
    full_where = f"{where_sql} AND {gap_condition}" if where_sql else f"WHERE {gap_condition}"

    with _connect() as conn:
        rows = conn.execute(f"""
            SELECT
                MAX(query) AS query,
                COUNT(*) AS occurrences,
                AVG(confidence_score) AS avg_confidence,
                AVG(top_relevance) AS avg_relevance,
                MAX(timestamp) AS last_seen,
                MAX(query_type) AS query_type,
                MAX(processing_status) AS status,
                SUM(CASE WHEN source_count = 0 THEN 1 ELSE 0 END) AS zero_source_hits
            FROM query_logs
            {full_where}
            GROUP BY COALESCE(normalized_query, LOWER(TRIM(query)))
            ORDER BY occurrences DESC, last_seen DESC
            LIMIT ?
        """, [*params, limit]).fetchall()

    return [
        {
            "query": r["query"],
            "occurrences": r["occurrences"],
            "avg_confidence": round(r["avg_confidence"], 4) if r["avg_confidence"] is not None else None,
            "avg_relevance": round(r["avg_relevance"], 4) if r["avg_relevance"] is not None else None,
            "last_seen": r["last_seen"],
            "query_type": r["query_type"] or "unknown",
            "status": r["status"] or "unknown",
            "gap_severity": "critical" if (r["occurrences"] >= 2 or (r["zero_source_hits"] or 0) > 0) else "monitor",
        }
        for r in rows
    ]


def get_recurring_themes(limit=10, domain=None, query_type=None, confidence_level=None, status=None, days=None):
    initialize_analytics_db()
    where_sql, params = _build_where(domain, query_type, confidence_level, status, days)

    with _connect() as conn:
        rows = conn.execute(
            f"SELECT query, confidence_score FROM query_logs {where_sql}",
            params,
        ).fetchall()

    counts = Counter()
    conf_sums = Counter()
    conf_counts = Counter()

    for row in rows:
        words = set(re.findall(r"[a-zA-Z]{3,}", (row["query"] or "").lower())) - _STOPWORDS
        for word in words:
            counts[word] += 1
            if isinstance(row["confidence_score"], (int, float)):
                conf_sums[word] += row["confidence_score"]
                conf_counts[word] += 1

    return [
        {
            "theme": word,
            "count": count,
            "avg_confidence": round(conf_sums[word] / conf_counts[word], 4) if conf_counts[word] else None,
        }
        for word, count in counts.most_common(limit)
    ]


def get_recent_queries(limit=20, domain=None, query_type=None, confidence_level=None, status=None, days=None):
    initialize_analytics_db()
    where_sql, params = _build_where(domain, query_type, confidence_level, status, days)

    with _connect() as conn:
        rows = conn.execute(f"""
            SELECT
                id, query, timestamp, query_type, domain,
                processing_status, confidence_score, confidence_level,
                generation_mode, top_relevance, needs_clarification,
                source_count, source_documents, sources
            FROM query_logs
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
        """, [*params, limit]).fetchall()

    items = []
    for row in rows:
        item = dict(row)
        for json_col in ("sources", "source_documents"):
            try:
                item[json_col] = json.loads(item[json_col] or "[]")
            except (TypeError, json.JSONDecodeError):
                item[json_col] = []
        item["needs_clarification"] = bool(item.get("needs_clarification"))
        items.append(item)
    return items