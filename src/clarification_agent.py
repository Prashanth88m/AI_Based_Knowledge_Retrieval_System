"""Targeted clarification for incomplete or unresolved user questions."""

from dataclasses import asdict, dataclass
import re

from src.query_understanding import understand_query


_REQUEST_START = re.compile(
    r"\b(?:what is|what are|why|how|explain|describe|compare|define|list|"
    r"summarize|summarise|outline|tell me)\b",
    re.IGNORECASE,
)
_REFERENCE = re.compile(
    r"\b(?:this|that|it|they|them|these|those|its|their)\b",
    re.IGNORECASE,
)
_MISSING_SUBJECT = re.compile(
    r"\b(?:what is|what are|tell me about|explain|describe|list|"
    r"what are the)\s+(?:the\s+)?(?:advantages|disadvantages|benefits|"
    r"risks|types|steps|limitations|features)\s*[?.!]*$",
    re.IGNORECASE,
)
_EMPTY_REFERENCE_QUERIES = {
    "help",
    "more information",
    "tell me more",
    "explain this",
    "what about it",
    "what is it",
    "details please",
    "compare them",
}
_ALL_REQUESTS_PREFIX = "answer all requested parts:"
_ORDINALS = {
    "first": 0,
    "1st": 0,
    "one": 0,
    "second": 1,
    "2nd": 1,
    "two": 1,
    "third": 2,
    "3rd": 2,
    "three": 2,
}
_STOPWORDS = {
    "about", "all", "and", "are", "does", "first", "for", "how", "is",
    "it", "me", "of", "one", "please", "second", "the", "third", "this",
    "that", "them", "they", "what", "which", "would",
}


@dataclass(frozen=True)
class ClarificationAssessment:
    """Clarification decision and a concise, user-facing follow-up question."""

    requires_clarification: bool
    follow_up_question: str | None
    reason: str | None
    information_requests: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        result = asdict(self)
        result["information_requests"] = list(self.information_requests)
        return result


class ClarificationAgent:
    """Find unresolved references, missing subjects, and oversized compound asks."""

    def assess(
        self,
        query: str,
        conversation_context: str | None = None,
    ) -> ClarificationAssessment:
        normalised = " ".join(query.casefold().split()).strip(" ?.!\t\r\n")
        has_context = bool(conversation_context and conversation_context.strip())
        if not normalised:
            return self._needs(
                "What topic or question would you like help with?",
                "The query is empty.",
            )

        if normalised.startswith(_ALL_REQUESTS_PREFIX):
            return ClarificationAssessment(False, None, None)

        request_matches = list(_REQUEST_START.finditer(query))
        information_requests = self._request_parts(query, request_matches)
        if len(request_matches) > 2:
            return self._needs(
                "I found several separate requests. Which one should I address first?",
                "The query contains more than two distinct information requests.",
                information_requests,
            )

        if _MISSING_SUBJECT.search(query) and not has_context:
            return self._needs(
                "Which topic should I focus on?",
                "The request asks about a property but does not identify its subject.",
            )

        if normalised in _EMPTY_REFERENCE_QUERIES and not has_context:
            if normalised in {"what about it", "compare them"}:
                question = "Which topic or items are you referring to?"
            elif normalised == "what is it":
                question = "What topic or term would you like me to define?"
            else:
                question = "What topic or concept would you like me to explain?"
            return self._needs(
                question,
                "The query does not identify a topic.",
            )

        if _REFERENCE.search(query) and len(normalised.split()) <= 6 and not has_context:
            return self._needs(
                "What does the reference in your question refer to?",
                "A short pronoun-based query has no available conversation context.",
            )

        if (
            re.search(r"\b(?:compare|difference between|differentiate)\b", query, re.I)
            and _REFERENCE.search(query)
            and not has_context
        ):
            return self._needs(
                "Which two topics or items would you like me to compare?",
                "One side of the comparison is an unresolved reference.",
            )

        understanding = understand_query(query)
        if understanding.requires_clarification and not has_context:
            return self._needs(
                "Could you add the specific topic or concept you mean?",
                "The existing query classifier marked the request as incomplete.",
            )

        return ClarificationAssessment(
            False,
            None,
            None,
            information_requests if len(information_requests) > 1 else (),
        )

    @staticmethod
    def refine_query(original_query: str, clarification_response: str) -> str:
        """Resolve pronouns where possible, retaining both parts of the request."""
        response = " ".join(clarification_response.split()).strip()
        if not response:
            raise ValueError("A clarification response must not be empty.")
        if len(response) > 500:
            raise ValueError("A clarification response must be 500 characters or fewer.")

        request_matches = list(_REQUEST_START.finditer(original_query))
        if len(request_matches) > 2:
            response_words = {
                word.casefold()
                for word in re.findall(r"[a-z0-9]+", response, re.IGNORECASE)
                if word.casefold() not in _STOPWORDS
            }
            if re.search(r"\b(?:all|both|everything)\b", response, re.IGNORECASE):
                return f"{_ALL_REQUESTS_PREFIX} {original_query.strip()}"

            ordinal_match = re.search(
                r"\b(first|1st|one|second|2nd|two|third|3rd|three)\b",
                response,
                re.IGNORECASE,
            )
            parts = ClarificationAgent._request_parts(
                original_query,
                request_matches,
            )
            selected_index = (
                _ORDINALS[ordinal_match.group(1).casefold()]
                if ordinal_match
                else None
            )
            if selected_index is None:
                overlaps = [
                    len(
                        response_words
                        & {
                            word.casefold()
                            for word in re.findall(r"[a-z0-9]+", part, re.IGNORECASE)
                            if word.casefold() not in _STOPWORDS
                        }
                    )
                    for part in parts
                ]
                best_overlap = max(overlaps, default=0)
                if best_overlap:
                    best_matches = [
                        index for index, value in enumerate(overlaps)
                        if value == best_overlap
                    ]
                    if len(best_matches) == 1:
                        selected_index = best_matches[0]
            if selected_index is not None and selected_index < len(parts):
                return parts[selected_index]

        if _REFERENCE.search(original_query):
            refined = _REFERENCE.sub(response, original_query)
            return " ".join(refined.split())
        return f"{original_query.strip()} Additional context: {response}"

    @staticmethod
    def _request_parts(
        query: str,
        matches: list[re.Match],
    ) -> tuple[str, ...]:
        parts = []
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(query)
            part = query[match.start():end].strip(" ,;:.!?")
            part = re.sub(r"\s+(?:and|then|also)$", "", part, flags=re.IGNORECASE)
            part = part.strip(" ,;:.!?")
            if part:
                parts.append(part)
        return tuple(parts)

    @staticmethod
    def _needs(
        question: str,
        reason: str,
        information_requests: tuple[str, ...] = (),
    ) -> ClarificationAssessment:
        return ClarificationAssessment(
            True,
            question,
            reason,
            information_requests,
        )


clarification_agent = ClarificationAgent()
