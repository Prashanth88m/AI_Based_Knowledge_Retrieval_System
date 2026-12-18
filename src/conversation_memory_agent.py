"""Bounded, per-conversation context selection; never writes to the knowledge base."""

from dataclasses import asdict, dataclass
import re
from typing import Mapping, Sequence


MAX_CONTEXT_CHARS = 2400
MAX_RELEVANT_TURNS = 3
MAX_ANSWER_CHARS_PER_TURN = 650

_WORD = re.compile(r"[a-z0-9][a-z0-9_-]*", re.IGNORECASE)
_REFERENCE = re.compile(
    r"\b(?:it|its|they|them|their|this|that|these|those|above|previously|"
    r"same|former|latter)\b",
    re.IGNORECASE,
)
_FOLLOW_UP = re.compile(
    r"\b(?:what about|how about|tell me more|go on|continue|and then|"
    r"also explain|elaborate|same topic)\b",
    re.IGNORECASE,
)
_PRIOR_RESOLVED_QUESTION = re.compile(
    r"^Earlier resolved question:\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_PRIOR_QUESTION = re.compile(
    r"^Earlier user question:\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
_QUESTION_PREFIX = re.compile(
    r"^(?:what\s+(?:is|are)|who\s+is|define|explain|describe|tell me about)\s+",
    re.IGNORECASE,
)
_LIST_SUBJECT_PREFIX = re.compile(
    r"^(?:the\s+)?(?:types?|kinds?|categories|forms|components|elements|parts)"
    r"\s+(?:of|in)\s+",
    re.IGNORECASE,
)
_POSSESSIVE_REFERENCE = re.compile(r"\b(?:its|their)\s+([a-z][a-z-]*)\b", re.I)
_SINGULAR_REFERENCE = re.compile(r"\b(?:it|this|that)\b", re.I)
_STOPWORDS = {
    "about", "after", "again", "also", "and", "any", "are", "because",
    "before", "between", "but", "can", "could", "describe", "does", "explain",
    "for", "from", "give", "has", "have", "how", "into", "its", "list",
    "make", "more", "most", "much", "need", "of", "on", "or", "please",
    "show", "some", "tell", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "under",
    "use", "was", "what", "when", "where", "which", "who", "why", "with",
    "would", "your",
}


@dataclass(frozen=True)
class ConversationContext:
    """Selected context and evidence references for the current follow-up."""

    text: str
    referenced_documents: tuple[str, ...]
    relevant_turn_indexes: tuple[int, ...]

    @property
    def is_available(self) -> bool:
        return bool(self.text)

    def to_dict(self) -> dict:
        result = asdict(self)
        result["referenced_documents"] = list(self.referenced_documents)
        result["relevant_turn_indexes"] = list(self.relevant_turn_indexes)
        return result


class ConversationMemoryAgent:
    """Select a small, topic-relevant slice of session conversation memory."""

    def build_entry(
        self,
        query: str,
        response: object | None,
        clarification_responses: Sequence[str] = (),
    ) -> dict:
        generation = getattr(response, "response_generation", None)
        answer = getattr(generation, "answer", "") if generation else ""
        sources = getattr(generation, "sources", ()) if generation else ()
        resolved_query = getattr(response, "resolved_query", None)
        if not isinstance(resolved_query, str) or not resolved_query.strip():
            resolved_query = query.strip()
        documents = []
        source_references = []
        for source in sources:
            name = getattr(source, "source_document", None)
            chunk_id = getattr(source, "chunk_id", None)
            if name:
                documents.append(str(name))
            if name or chunk_id:
                source_references.append(
                    {
                        "document": str(name) if name else None,
                        "chunk_id": str(chunk_id) if chunk_id else None,
                        "evidence_id": getattr(source, "evidence_id", None),
                    }
                )
        return {
            "query": query.strip(),
            "resolved_query": resolved_query.strip(),
            "clarification_responses": [
                value.strip() for value in clarification_responses if value.strip()
            ],
            "answer": str(answer)[:MAX_ANSWER_CHARS_PER_TURN],
            "referenced_documents": list(dict.fromkeys(documents)),
            "sources": source_references,
            "topics": sorted(self._keywords(query)),
        }

    def select_context(
        self,
        query: str,
        memory: Sequence[Mapping],
    ) -> ConversationContext:
        query_terms = self._keywords(query)
        if not memory:
            return ConversationContext("", (), ())

        direct_reference = bool(_REFERENCE.search(query) or _FOLLOW_UP.search(query))
        scored: list[tuple[float, int, Mapping]] = []
        for index, entry in enumerate(memory):
            entry_terms = self._entry_keywords(entry)
            overlap = len(query_terms & entry_terms)
            denominator = max(1, len(query_terms))
            score = overlap / denominator
            if score > 0:
                scored.append((score, index, entry))

        if direct_reference:
            if scored:
                scored.sort(key=lambda item: (-item[0], -item[1]))
                selected = [scored[0]]
            else:
                selected = [(1.0, len(memory) - 1, memory[-1])]
        else:
            scored.sort(key=lambda item: (-item[0], -item[1]))
            selected = sorted(scored[:MAX_RELEVANT_TURNS], key=lambda item: item[1])

        if not selected:
            return ConversationContext("", (), ())

        blocks = []
        documents: list[str] = []
        indexes = []
        for _, index, entry in selected:
            query_text = str(entry.get("query", "")).strip()
            if query_text:
                block = f"Earlier user question: {query_text}"
            else:
                block = ""
            resolved_query = str(entry.get("resolved_query", "")).strip()
            if resolved_query and resolved_query.casefold() != query_text.casefold():
                block += f"\nEarlier resolved question: {resolved_query}"
            clarifications = entry.get("clarification_responses", ())
            if clarifications:
                block += "\nClarification: " + "; ".join(map(str, clarifications))
            answer = str(entry.get("answer", "")).strip()
            if answer:
                block += "\nEarlier answer: " + answer[:MAX_ANSWER_CHARS_PER_TURN]
            source_refs = entry.get("sources", ())
            if source_refs:
                refs = [
                    f"{source.get('document') or 'Unknown document'}"
                    + (
                        f" (chunk {source['chunk_id']})"
                        if source.get("chunk_id")
                        else ""
                    )
                    for source in source_refs
                    if isinstance(source, Mapping)
                ]
                if refs:
                    block += "\nReferenced sources: " + ", ".join(refs)
            blocks.append(block)
            documents.extend(map(str, entry.get("referenced_documents", ())))
            indexes.append(index)

        text = "\n\n".join(blocks)[:MAX_CONTEXT_CHARS]
        return ConversationContext(
            text=text,
            referenced_documents=tuple(dict.fromkeys(documents)),
            relevant_turn_indexes=tuple(indexes),
        )

    def resolve_query(self, query: str, context: str) -> str:
        """Replace a short follow-up reference using the selected prior question."""
        if not context.strip() or not _REFERENCE.search(query):
            return query.strip()

        match = (
            _PRIOR_RESOLVED_QUESTION.search(context)
            or _PRIOR_QUESTION.search(context)
        )
        if not match:
            return query.strip()

        subject = _QUESTION_PREFIX.sub("", match.group(1).strip().rstrip("?.!"))
        subject = _LIST_SUBJECT_PREFIX.sub("", subject).strip(" .?!")
        subject = re.sub(r"^(?:the|a|an)\s+", "", subject, flags=re.IGNORECASE)
        if not subject:
            return query.strip()

        def replace_possessive(reference: re.Match[str]) -> str:
            return f"the {reference.group(1)} of {subject}"

        resolved = _POSSESSIVE_REFERENCE.sub(replace_possessive, query, count=1)
        if resolved == query:
            resolved = _SINGULAR_REFERENCE.sub(subject, query, count=1)
        return " ".join(resolved.split())

    @staticmethod
    def _keywords(text: str) -> set[str]:
        return {
            token.casefold()
            for token in _WORD.findall(text)
            if len(token) > 2 and token.casefold() not in _STOPWORDS
        }

    def _entry_keywords(self, entry: Mapping) -> set[str]:
        parts = [
            str(entry.get("query", "")),
            str(entry.get("resolved_query", "")),
            str(entry.get("answer", "")),
            " ".join(map(str, entry.get("clarification_responses", ()))),
            " ".join(map(str, entry.get("referenced_documents", ()))),
            " ".join(map(str, entry.get("topics", ()))),
        ]
        return self._keywords(" ".join(parts))


conversation_memory_agent = ConversationMemoryAgent()
