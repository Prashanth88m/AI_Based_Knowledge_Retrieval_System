"""M2.2 Retrieval Agent built on the existing semantic search implementation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
import re
from typing import Any, Callable

from src.query_understanding import QueryUnderstandingResult, understand_query


SearchFunction = Callable[[str, int | None], list[dict]]
MAX_MULTI_PASSAGE_RESULTS = 12
_MULTI_PASSAGE_PATTERN = re.compile(
    r"\b(?:types?|kinds?|categories|forms|components|elements|parts|principles|"
    r"stages|phases|methods|approaches|examples|varieties|classifications)\b",
    re.IGNORECASE,
)
_DUPLICATE_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "the", "to", "with",
}
_QUERY_INTENT_WORDS = {
    "about", "are", "category", "categories", "component", "components", "define",
    "definition", "describe", "different", "element", "elements", "example",
    "examples", "explain", "form", "forms", "is", "kind", "kinds", "list",
    "meaning", "method", "methods", "of", "part", "parts", "principle",
    "principles", "stage", "stages", "the", "their", "these", "this", "those",
    "type", "types", "what", "which", "who", "its", "it","three", "main", "each", "how", "one", "learns",
}
_DEFINITION_QUERY_PATTERN = re.compile(
    r"\b(?:what\s+is|define|definition\s+of|meaning\s+of)\b",
    re.IGNORECASE,
)
_DEFINITION_SENTENCE_PATTERN = re.compile(
    r"\b(?:is|are)\s+(?:a|an|the)\b|\b(?:means|refers to|defined as|"
    r"uses|works|learns)\b",
    re.IGNORECASE,
)
_CATEGORY_DECLARATION_PATTERN = re.compile(
    r"\b(?:divided|classified|grouped)\s+into\s+(?:\w+\s+)?"
    r"(?:major\s+)?(?:categories|types|kinds)\s*:\s*(?P<items_a>[^.!?]+)"
    r"|\b(?:categories|types|kinds|components|principles|elements)"
    r"\s+(?:include|are)\s*:?\s*(?P<items_b>[^.!?]+)",
    re.IGNORECASE,
)
_STRUCTURE_DECLARATION_PATTERN = re.compile(
    r"\b(?:consists of|comprises)\s+(?:three|3)\s+"
    r"(?:important\s+)?(?:principles|components|elements)\b",
    re.IGNORECASE,
)
_CATEGORY_LABEL_PATTERN = re.compile(
    r"(?:^|[\s.!?])([A-Za-z][A-Za-z-]*(?:\s+[A-Za-z][A-Za-z-]*){0,2}):"
)


def _query_terms(query: str) -> set[str]:
    return {
        term
        for term in re.findall(r"[a-z0-9]+", query.casefold())
        if len(term) > 2
        and term not in _QUERY_INTENT_WORDS
        and term not in _DUPLICATE_STOPWORDS
    }


def _split_sentences(text: str) -> list[str]:
    return [
        sentence.strip(" \t\r\n-•")
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
        if sentence.strip(" \t\r\n-•")
    ]


def _definition_candidate(
    result: RetrievalResult,
    query_terms: set[str],
) -> bool:
    if not query_terms:
        return False
    for sentence in _split_sentences(result.retrieved_text):
        words = set(re.findall(r"[a-z0-9]+", sentence.casefold()))
        if (
            query_terms.issubset(words)
            and _DEFINITION_SENTENCE_PATTERN.search(sentence)
            and sentence.rstrip().endswith((".", "!", "?", ";"))
        ):
            return True
    return False


def _structured_category_group(
    ranked_results: list[RetrievalResult],
    query: str,
) -> tuple[RetrievalResult, ...] | None:
    query_terms = _query_terms(query)
    if not query_terms:
        return None

    anchors = []
    for result in ranked_results:
        for sentence in _split_sentences(result.retrieved_text):
            topic_coverage = len(
                query_terms & set(re.findall(r"[a-z0-9]+", sentence.casefold()))
            ) / len(query_terms)
            if topic_coverage < 0.75:
                continue
            declaration = _CATEGORY_DECLARATION_PATTERN.search(sentence)
            structured = _STRUCTURE_DECLARATION_PATTERN.search(sentence)
            if declaration or (
                structured and re.search(r"\btriad\b", query, re.IGNORECASE)
            ):
                items = (
                    declaration.group("items_a") or declaration.group("items_b")
                    if declaration
                    else ""
                )
                category_names = [
                    " ".join(name.strip(" .:;-").split()).casefold()
                    for name in re.split(r",|\band\b", items, flags=re.IGNORECASE)
                    if name.strip(" .:;-")
                ]
                anchors.append(
                    (result, category_names, bool(declaration))
                )

    if not anchors:
        if re.search(r"\btriad\b", query, re.IGNORECASE):
            for result in ranked_results:
                words = set(re.findall(r"[a-z0-9]+", result.retrieved_text.casefold()))
                if (
                    query_terms.issubset(words)
                    and _STRUCTURE_DECLARATION_PATTERN.search(result.retrieved_text)
                ):
                    anchors.append((result, [], False))

    if not anchors:
        return None

    anchor, category_names, has_explicit_items = min(
        anchors,
        key=lambda item: item[0].cosine_distance,
    )
    if anchor.chunk_index is None:
        return (anchor,)

    group = []
    for result in ranked_results:
        if (
            result.source_document.casefold() != anchor.source_document.casefold()
            or result.chunk_index is None
            or not anchor.chunk_index <= result.chunk_index <= anchor.chunk_index + 3
        ):
            continue
        if result.chunk_index == anchor.chunk_index:
            group.append(result)
            continue

        has_labelled_parts = bool(_CATEGORY_LABEL_PATTERN.search(result.retrieved_text))
        has_named_category = any(
            re.search(
                rf"\b{re.escape(category)}\s*:",
                result.retrieved_text,
                re.IGNORECASE,
            )
            for category in category_names
        )
        if has_explicit_items and has_named_category:
            group.append(result)
        elif (
            not has_explicit_items
            and result.chunk_index == anchor.chunk_index + 1
            and has_labelled_parts
        ):
            group.append(result)

    if not group:
        return (anchor,)
    return tuple(sorted(group, key=lambda result: result.chunk_index or 0))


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
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Return serialisable data, omitting unavailable page/section metadata."""
        result = asdict(self)
        if self.page is None:
            result.pop("page")
        if self.section is None:
            result.pop("section")
        if not self.metadata:
            result.pop("metadata")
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
    candidate_diagnostics: tuple["RetrievalCandidateDiagnostic", ...] = ()

    def to_dict(self) -> dict:
        return {
            "original_query": self.original_query,
            "query_understanding": self.query_understanding.to_dict(),
            "status": self.status,
            "min_relevance_score": self.min_relevance_score,
            "results": [result.to_dict() for result in self.results],
            "message": self.message,
        }


@dataclass(frozen=True)
class RetrievalCandidateDiagnostic:
    """A raw search candidate and its disposition in the existing retrieval flow."""

    retrieval_rank: int
    candidate_rank: int | None
    selected_rank: int | None
    chunk_id: str
    source_document: str
    chunk_index: int | None
    page: int | None
    section: str | None
    cosine_distance: float
    relevance_score: float
    retrieved_text: str
    duplicate_count: int
    decision: str
    reason: str
    duplicate_of_chunk_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        result = asdict(self)
        if self.chunk_index is None:
            result.pop("chunk_index")
        if self.page is None:
            result.pop("page")
        if self.section is None:
            result.pop("section")
        if self.duplicate_of_chunk_id is None:
            result.pop("duplicate_of_chunk_id")
        if not self.metadata:
            result.pop("metadata")
        return result


def _candidate_diagnostics(
    candidates: list[dict],
    unique_candidates: dict[str, dict],
    canonical_indices: dict[str, int],
    ranked_results: list[RetrievalResult],
    selected_results: tuple[RetrievalResult, ...],
    duplicate_counts: dict[str, int],
    min_relevance_score: float,
    selection_decisions: dict[str, tuple[str, str]],
) -> tuple[RetrievalCandidateDiagnostic, ...]:
    ranked_position = {
        result.chunk_id: rank
        for rank, result in enumerate(ranked_results, start=1)
    }
    selected_position = {
        result.chunk_id: rank
        for rank, result in enumerate(selected_results, start=1)
    }
    diagnostics = []
    for retrieval_rank, candidate in enumerate(candidates, start=1):
        text = str(candidate["text"])
        key = _normalise_content(text)
        canonical = unique_candidates[key]
        canonical_id = str(canonical["chunk_id"])
        distance = float(candidate["distance"])
        relevance = _relevance_score(distance)
        candidate_id = str(candidate["chunk_id"])
        is_duplicate = retrieval_rank - 1 != canonical_indices[key]

        if is_duplicate:
            decision = "duplicate_content"
            reason = "A lower-distance candidate with identical normalized text was retained."
            duplicate_of = canonical_id
        elif relevance < min_relevance_score:
            decision = "below_min_relevance"
            reason = "The candidate relevance score was below the configured minimum."
            duplicate_of = None
        elif candidate_id in selected_position:
            decision = "selected"
            reason = "The existing selector included this candidate."
            duplicate_of = None
        else:
            decision, reason = selection_decisions.get(
                candidate_id,
                (
                    "not_selected",
                    "The candidate passed the relevance filter but was not returned "
                    "by the existing selector.",
                ),
            )
            duplicate_of = None

        diagnostics.append(
            RetrievalCandidateDiagnostic(
                retrieval_rank=retrieval_rank,
                candidate_rank=ranked_position.get(candidate_id),
                selected_rank=selected_position.get(candidate_id),
                chunk_id=candidate_id,
                source_document=str(candidate.get("source") or "Unknown"),
                chunk_index=candidate.get("chunk_index"),
                page=candidate.get("page"),
                section=candidate.get("section"),
                cosine_distance=distance,
                relevance_score=relevance,
                retrieved_text=text,
                duplicate_count=duplicate_counts[key],
                decision=decision,
                reason=reason,
                duplicate_of_chunk_id=duplicate_of,
                metadata=dict(candidate.get("metadata") or {}),
            )
        )
    return tuple(diagnostics)


def _normalise_content(text: str) -> str:
    return " ".join(text.casefold().split())


def _near_duplicate(
    first: str,
    second: str,
    *,
    preserve_distinct_terms: bool = False,
) -> bool:
    first_normalised = _normalise_content(first)
    second_normalised = _normalise_content(second)
    if preserve_distinct_terms:
        first_terms = {
            term for term in re.findall(r"[a-z0-9]+", first_normalised)
            if term not in _DUPLICATE_STOPWORDS
        }
        second_terms = {
            term for term in re.findall(r"[a-z0-9]+", second_normalised)
            if term not in _DUPLICATE_STOPWORDS
        }
        if first_terms != second_terms:
            return False
    return SequenceMatcher(None, first_normalised, second_normalised).ratio() >= 0.94


def _select_results(
    ranked_results: list[RetrievalResult],
    query: str,
    top_k: int,
    selection_decisions: dict[str, tuple[str, str]] | None = None,
) -> tuple[RetrievalResult, ...]:
    is_multi_passage = bool(_MULTI_PASSAGE_PATTERN.search(query))
    if is_multi_passage:
        structured_group = _structured_category_group(ranked_results, query)
        if structured_group:
            if selection_decisions is not None:
                selected_ids = {result.chunk_id for result in structured_group}
                for result in ranked_results:
                    if result.chunk_id not in selected_ids:
                        selection_decisions[result.chunk_id] = (
                            "not_selected",
                            "The candidate was outside the matched structured category group.",
                        )
            return structured_group

    if _DEFINITION_QUERY_PATTERN.search(query):
        query_terms = _query_terms(query)
        definition_results = [
            result
            for result in ranked_results
            if _definition_candidate(result, query_terms)
        ]
        if definition_results:
            selected = min(
                definition_results,
                key=lambda result: result.cosine_distance,
            )
            if selection_decisions is not None:
                definition_ids = {result.chunk_id for result in definition_results}
                for result in ranked_results:
                    if result.chunk_id == selected.chunk_id:
                        continue
                    if result.chunk_id in definition_ids:
                        reason = "A higher-ranked direct-definition candidate was selected."
                    else:
                        reason = "The candidate did not contain a direct definition."
                    selection_decisions[result.chunk_id] = (
                        "not_selected",
                        reason,
                    )
            return (selected,)

    if re.search(r"\btriad\b", query, re.IGNORECASE):
        structured_group = _structured_category_group(ranked_results, query)
        if structured_group:
            if selection_decisions is not None:
                selected_ids = {result.chunk_id for result in structured_group}
                for result in ranked_results:
                    if result.chunk_id not in selected_ids:
                        selection_decisions[result.chunk_id] = (
                            "not_selected",
                            "The candidate was outside the matched structured category group.",
                        )
            return structured_group

    result_limit = (
        min(MAX_MULTI_PASSAGE_RESULTS, max(top_k, top_k * 3))
        if is_multi_passage
        else top_k
    )
    remaining = list(ranked_results)
    selected: list[RetrievalResult] = []

    while remaining and len(selected) < result_limit:
        best_index = 0
        best_key = None
        for index, candidate in enumerate(remaining):
            duplicate_of = next(
                (
                    chosen
                    for chosen in selected
                    if _near_duplicate(
                        candidate.retrieved_text,
                        chosen.retrieved_text,
                        preserve_distinct_terms=is_multi_passage,
                    )
                ),
                None,
            )
            if duplicate_of is not None:
                if selection_decisions is not None:
                    selection_decisions[candidate.chunk_id] = (
                        "near_duplicate",
                        f"Near-duplicate of selected chunk {duplicate_of.chunk_id}.",
                    )
                continue

            adjacent_context = (
                is_multi_passage
                and candidate.chunk_index is not None
                and any(
                    candidate.source_document.casefold()
                    == chosen.source_document.casefold()
                    and chosen.chunk_index is not None
                    and abs(candidate.chunk_index - chosen.chunk_index) == 1
                    for chosen in selected
                )
            )
            adjusted_distance = candidate.cosine_distance - (
                0.02 if adjacent_context else 0.0
            )
            candidate_key = (adjusted_distance, candidate.cosine_distance)
            if best_key is None or candidate_key < best_key:
                best_index = index
                best_key = candidate_key

        if best_key is None:
            break
        selected.append(remaining.pop(best_index))

    if selection_decisions is not None:
        for result in remaining:
            if result.chunk_id not in selection_decisions:
                reason = (
                    "The maximum result count was reached."
                    if len(selected) >= result_limit
                    else "The candidate was not selected by the existing selector."
                )
                selection_decisions[result.chunk_id] = ("not_selected", reason)

    return tuple(selected)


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
    *,
    include_diagnostics: bool = False,
) -> RetrievalResponse:
    """Route a query, retrieve all candidates, then filter and rank the best chunks.

    The existing vector search returns cosine *distance*, where lower values are
    more relevant. This agent converts it to ``1 - distance`` for thresholding and
    user-facing relevance scores, filters near duplicates, and selects complementary
    results. Category/list questions may return up to three times ``top_k`` results,
    capped at a fixed maximum. Raw-candidate diagnostics are opt-in so normal
    application responses do not retain all candidate passage text.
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

        candidates = search_function(
            query_understanding.original_query.strip(), None
        )

        print("\n--- TOP RETRIEVAL CANDIDATES ---")
        for item in sorted(candidates, key=lambda x: x["distance"])[:12]:
            print(
                f"Chunk: {item['chunk_index']} | "
                f"Distance: {item['distance']:.4f} | "
                f"Text: {item['text'][:180]}"
            )
        print("--- END CANDIDATES ---\n")
    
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
    canonical_indices: dict[str, int] = {}
    duplicate_counts: dict[str, int] = {}
    for candidate_index, candidate in enumerate(candidates):
        text = str(candidate["text"])
        key = _normalise_content(text)
        duplicate_counts[key] = duplicate_counts.get(key, 0) + 1
        distance = float(candidate["distance"])
        current = unique_candidates.get(key)
        if current is None or distance < float(current["distance"]):
            unique_candidates[key] = candidate
            canonical_indices[key] = candidate_index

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
                metadata=dict(candidate.get("metadata") or {}),
            )
        )

    ranked_results.sort(key=lambda result: result.cosine_distance)
    selection_decisions: dict[str, tuple[str, str]] = {}
    selected_results = _select_results(
        ranked_results,
        query,
        top_k,
        selection_decisions if include_diagnostics else None,
    )
    candidate_diagnostics = (
        _candidate_diagnostics(
            candidates,
            unique_candidates,
            canonical_indices,
            ranked_results,
            selected_results,
            duplicate_counts,
            min_relevance_score,
            selection_decisions,
        )
        if include_diagnostics
        else ()
    )
    if not selected_results:
        return RetrievalResponse(
            original_query=query,
            query_understanding=query_understanding,
            status="no_relevant_results",
            min_relevance_score=min_relevance_score,
            results=(),
            message="No passages met the configured relevance threshold.",
            candidate_diagnostics=candidate_diagnostics,
        )

    return RetrievalResponse(
        original_query=query,
        query_understanding=query_understanding,
        status="retrieved",
        min_relevance_score=min_relevance_score,
        results=selected_results,
        message=f"Retrieved {len(selected_results)} relevant passage(s).",
        candidate_diagnostics=candidate_diagnostics,
    )
