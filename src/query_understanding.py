"""Deterministic query classification for the M2.1 Query Understanding Agent."""

from dataclasses import asdict, dataclass
import re


ROUTE_RETRIEVAL = "retrieve"
ROUTE_CLARIFICATION = "clarification_required"


@dataclass(frozen=True)
class QueryUnderstandingResult:
    """Structured, explainable result returned before knowledge-base retrieval."""

    original_query: str
    query_type: str
    classification_confidence: float
    routing_decision: str
    requires_clarification: bool
    explanation: tuple[str, ...]

    def to_dict(self) -> dict:
        """Return a serialisable representation for a UI, log, or future orchestrator."""
        result = asdict(self)
        result["explanation"] = list(self.explanation)
        return result


_COMPARATIVE_PATTERNS = (
    (r"\bdifference between\b", "Matched comparative phrase: 'difference between'."),
    (r"\bdiffer(?:ence|ent|)\b", "Matched comparative word: 'differ'."),
    (r"\bcompare\b", "Matched comparative word: 'compare'."),
    (r"\bcontrast\b", "Matched comparative word: 'contrast'."),
    (r"\bversus\b|\bvs\.?\b", "Matched comparative marker: 'versus/vs'."),
    (r"\badvantages? (?:and|/|versus) disadvantages?\b", "Matched advantages/disadvantages comparison."),
    (r"\bbetter than\b", "Matched comparative phrase: 'better than'."),
)

_PROCEDURAL_PATTERNS = (
    (r"\bhow to\b|\bhow do i\b|\bhow can i\b", "Matched action-oriented 'how to' phrase."),
    (r"\bwhat steps\b|\bsteps (?:are )?involved\b", "Matched request for steps."),
    (r"\bprocedure\b|\bprocess for\b", "Matched procedural word or phrase."),
    (r"\binstall\b|\bconfigure\b|\bset up\b|\bcreate\b", "Matched action verb requiring a procedure."),
)

_FACTUAL_PATTERNS = (
    (r"\bwhat is\b|\bwhat are\b", "Matched factual question form: 'what is/are'."),
    (r"\bdefine\b|\bmeaning of\b|\bpurpose of\b", "Matched factual definition or purpose request."),
    (r"\bwho\b|\bwhen\b|\bwhere\b|\bwhy\b", "Matched factual interrogative."),
    (r"\bexplain\b|\bdescribe\b|\btypes of\b|\blist\b", "Matched factual explanation or listing request."),
)

_AMBIGUOUS_EXACT = {
    "help",
    "more information",
    "tell me more",
    "explain this",
    "what about it",
    "what is it",
    "details please",
}


def _normalise(query: str) -> str:
    return " ".join(query.lower().split())


def _first_match(patterns: tuple[tuple[str, str], ...], query: str) -> str | None:
    for pattern, explanation in patterns:
        if re.search(pattern, query):
            return explanation
    return None


def understand_query(query: str) -> QueryUnderstandingResult:
    """Classify a query using transparent rules and return its next routing decision.

    Rule precedence is ambiguity, comparative, procedural, then factual. This keeps
    incomplete questions out of retrieval and ensures a comparison such as "How does
    supervised learning differ from unsupervised learning?" is not misclassified as
    procedural merely because it begins with "How".
    """
    original_query = query
    normalised_query = _normalise(query)
    words = re.findall(r"\b\w+\b", normalised_query)

    if not normalised_query:
        return QueryUnderstandingResult(
            original_query, "ambiguous", 1.0, ROUTE_CLARIFICATION, True,
            ("The query is empty after whitespace is removed.",),
        )

    if normalised_query in _AMBIGUOUS_EXACT:
        return QueryUnderstandingResult(
            original_query, "ambiguous", 0.95, ROUTE_CLARIFICATION, True,
            ("The query is a generic request without a specific topic.",),
        )

    if re.search(r"\b(this|that|it|they|them)\b", normalised_query) and len(words) <= 5:
        return QueryUnderstandingResult(
            original_query, "ambiguous", 0.9, ROUTE_CLARIFICATION, True,
            ("The short query depends on an unresolved reference or pronoun.",),
        )

    if len(words) <= 2 and not _first_match(_FACTUAL_PATTERNS, normalised_query):
        return QueryUnderstandingResult(
            original_query, "ambiguous", 0.85, ROUTE_CLARIFICATION, True,
            ("The query is too short to identify a clear information need.",),
        )

    comparative_explanation = _first_match(_COMPARATIVE_PATTERNS, normalised_query)
    if comparative_explanation:
        return QueryUnderstandingResult(
            original_query, "comparative", 0.95, ROUTE_RETRIEVAL, False,
            (comparative_explanation,),
        )

    procedural_explanation = _first_match(_PROCEDURAL_PATTERNS, normalised_query)
    if procedural_explanation:
        return QueryUnderstandingResult(
            original_query, "procedural", 0.9, ROUTE_RETRIEVAL, False,
            (procedural_explanation,),
        )

    factual_explanation = _first_match(_FACTUAL_PATTERNS, normalised_query)
    if factual_explanation:
        return QueryUnderstandingResult(
            original_query, "factual", 0.9, ROUTE_RETRIEVAL, False,
            (factual_explanation,),
        )

    return QueryUnderstandingResult(
        original_query, "factual", 0.65, ROUTE_RETRIEVAL, False,
        ("No specialised rule matched; a complete query defaults to factual retrieval.",),
    )
