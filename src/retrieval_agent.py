"""M2.2 Retrieval Agent built on the existing semantic search implementation."""

from dataclasses import asdict, dataclass
from typing import Callable

from src.query_understanding import QueryUnderstandingResult, understand_query


SearchFunction = Callable[[str, int | None], list[dict]]


@dataclass(frozen=True)
class RetrievalResult:
    """A relevant, deduplicated chunk returned by the Retrieval Agent."""

    original_query: str
    source_document: str
    chunk_id: str
    retrieved_text: str
    cosine_distance: float
    relevance_score: float
    chunk_index: int | None = None
    page: int | None = None
    section: str | None = None
    duplicate_count: int = 1

    def to_dict(self) -> dict:
        """Return serialisable data, omitting unavailable page/section metadata."""
        result = asdict(self)
        if self.page is None:
            result.pop("page")
        if self.section is None:
            result.pop("section")
        return result


@dataclass(frozen=True)
class RetrievalResponse:
    """The Retrieval Agent's routing outcome and ranked retrieval results."""

    original_query: str
    query_understanding: QueryUnderstandingResult
    status: str
    min_relevance_score: float
    results: tuple[RetrievalResult, ...]
    message: str

    def to_dict(self) -> dict:
        return {
            "original_query": self.original_query,
            "query_understanding": self.query_understanding.to_dict(),
            "status": self.status,
            "min_relevance_score": self.min_relevance_score,
            "results": [result.to_dict() for result in self.results],
            "message": self.message,
        }


def _normalise_content(text: str) -> str:
    return " ".join(text.casefold().split())


def _relevance_score(cosine_distance: float) -> float:
    """Convert lower-is-better cosine distance to a bounded higher-is-better score."""
    return max(0.0, min(1.0, 1.0 - cosine_distance))


def _validate_parameters(top_k: int, min_relevance_score: float) -> None:
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not 0.0 <= min_relevance_score <= 1.0:
        raise ValueError("min_relevance_score must be between 0.0 and 1.0")


def retrieve(
    query: str,
    top_k: int = 3,
    min_relevance_score: float = 0.30,
    search_function: SearchFunction | None = None,
) -> RetrievalResponse:
    """Route a query, retrieve all candidates, then filter and rank the best chunks.

    The existing vector search returns cosine *distance*, where lower values are
    more relevant. This agent converts it to ``1 - distance`` for thresholding and
    user-facing relevance scores, deduplicates exact content, then takes ``top_k``.
    """
    _validate_parameters(top_k, min_relevance_score)
    query_understanding = understand_query(query)

    if query_understanding.requires_clarification:
        return RetrievalResponse(
            original_query=query,
            query_understanding=query_understanding,
            status="clarification_required",
            min_relevance_score=min_relevance_score,
            results=(),
            message="Query requires clarification before retrieval.",
        )

    if search_function is None:
        # Delay this import so the agent remains unit-testable with an injected
        # search function and does not load the embedding stack unnecessarily.
        from src.vector_store import search_chunks

        search_function = search_chunks

    candidates = search_function(query_understanding.original_query.strip(), None)
    if not candidates:
        return RetrievalResponse(
            original_query=query,
            query_understanding=query_understanding,
            status="empty_knowledge_base",
            min_relevance_score=min_relevance_score,
            results=(),
            message="No indexed passages are available. Upload and ingest documents first.",
        )

    unique_candidates: dict[str, dict] = {}
    duplicate_counts: dict[str, int] = {}
    for candidate in candidates:
        text = str(candidate["text"])
        key = _normalise_content(text)
        duplicate_counts[key] = duplicate_counts.get(key, 0) + 1
        distance = float(candidate["distance"])
        current = unique_candidates.get(key)
        if current is None or distance < float(current["distance"]):
            unique_candidates[key] = candidate

    ranked_results = []
    for key, candidate in unique_candidates.items():
        cosine_distance = float(candidate["distance"])
        relevance_score = _relevance_score(cosine_distance)
        if relevance_score < min_relevance_score:
            continue

        ranked_results.append(
            RetrievalResult(
                original_query=query,
                source_document=str(candidate.get("source") or "Unknown"),
                chunk_id=str(candidate["chunk_id"]),
                retrieved_text=str(candidate["text"]),
                cosine_distance=cosine_distance,
                relevance_score=relevance_score,
                chunk_index=candidate.get("chunk_index"),
                page=candidate.get("page"),
                section=candidate.get("section"),
                duplicate_count=duplicate_counts[key],
            )
        )

    ranked_results.sort(key=lambda result: result.cosine_distance)
    selected_results = tuple(ranked_results[:top_k])
    if not selected_results:
        return RetrievalResponse(
            original_query=query,
            query_understanding=query_understanding,
            status="no_relevant_results",
            min_relevance_score=min_relevance_score,
            results=(),
            message="No passages met the configured relevance threshold.",
        )

    return RetrievalResponse(
        original_query=query,
        query_understanding=query_understanding,
        status="retrieved",
        min_relevance_score=min_relevance_score,
        results=selected_results,
        message=f"Retrieved {len(selected_results)} relevant passage(s).",
    )
