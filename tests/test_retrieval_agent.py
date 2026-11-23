"""Unit tests for the M2.2 Retrieval Agent."""

import unittest

from src.retrieval_agent import retrieve


def search_with(*candidates: dict):
    def fake_search(query: str, top_k: int | None) -> list[dict]:
        assert top_k is None
        return list(candidates)

    return fake_search


CYBER_FACTUAL = {
    "chunk_id": "cyber-1",
    "source": "cybersecurity.txt",
    "chunk_index": 2,
    "text": "The CIA triad consists of confidentiality, integrity, and availability.",
    "distance": 0.12,
}

ML_PROCEDURAL = {
    "chunk_id": "ml-1",
    "source": "machine_learning.txt",
    "chunk_index": 4,
    "text": "Train a model by preparing data, selecting an algorithm, fitting it, and evaluating it.",
    "distance": 0.20,
}


class RetrievalAgentTests(unittest.TestCase):
    def test_factual_query_returns_structured_result(self) -> None:
        response = retrieve(
            "What is the CIA triad in cybersecurity?",
            search_function=search_with(CYBER_FACTUAL),
        )
        result = response.results[0]

        self.assertEqual(response.status, "retrieved")
        self.assertEqual(result.original_query, "What is the CIA triad in cybersecurity?")
        self.assertEqual(result.source_document, "cybersecurity.txt")
        self.assertEqual(result.chunk_id, "cyber-1")
        self.assertEqual(result.retrieved_text, CYBER_FACTUAL["text"])
        self.assertEqual(result.cosine_distance, 0.12)
        self.assertAlmostEqual(result.relevance_score, 0.88)

    def test_procedural_query_routes_to_retrieval(self) -> None:
        response = retrieve(
            "What steps are involved in training a machine learning model?",
            search_function=search_with(ML_PROCEDURAL),
        )
        self.assertEqual(response.query_understanding.query_type, "procedural")
        self.assertEqual(response.status, "retrieved")

    def test_comparative_query_routes_to_retrieval(self) -> None:
        response = retrieve(
            "How does supervised learning differ from unsupervised learning?",
            search_function=search_with(ML_PROCEDURAL),
        )
        self.assertEqual(response.query_understanding.query_type, "comparative")
        self.assertEqual(response.status, "retrieved")

    def test_unavailable_query_is_filtered_by_threshold(self) -> None:
        response = retrieve(
            "What are the seven wonders of the world?",
            min_relevance_score=0.30,
            search_function=search_with({**CYBER_FACTUAL, "distance": 0.82}),
        )
        self.assertEqual(response.status, "no_relevant_results")
        self.assertEqual(response.results, ())

    def test_top_k_ranks_lowest_distance_first(self) -> None:
        response = retrieve(
            "What is phishing?",
            top_k=2,
            search_function=search_with(
                {**CYBER_FACTUAL, "chunk_id": "third", "text": "Third", "distance": 0.40},
                {**CYBER_FACTUAL, "chunk_id": "first", "text": "First", "distance": 0.10},
                {**CYBER_FACTUAL, "chunk_id": "second", "text": "Second", "distance": 0.20},
            ),
        )
        self.assertEqual([result.chunk_id for result in response.results], ["first", "second"])

    def test_duplicate_content_is_detected_and_collapsed(self) -> None:
        response = retrieve(
            "What is phishing?",
            search_function=search_with(
                {**CYBER_FACTUAL, "chunk_id": "duplicate-a", "text": "Same passage", "distance": 0.30},
                {**CYBER_FACTUAL, "chunk_id": "duplicate-b", "text": " same   passage ", "distance": 0.10},
            ),
        )
        self.assertEqual(len(response.results), 1)
        self.assertEqual(response.results[0].chunk_id, "duplicate-b")
        self.assertEqual(response.results[0].duplicate_count, 2)

    def test_metadata_is_preserved_only_when_available(self) -> None:
        response = retrieve(
            "What is phishing?",
            search_function=search_with({**CYBER_FACTUAL, "page": 4, "section": "Threats"}),
        )
        self.assertEqual(response.results[0].to_dict()["page"], 4)
        self.assertEqual(response.results[0].to_dict()["section"], "Threats")

    def test_unavailable_metadata_is_not_fabricated(self) -> None:
        response = retrieve("What is phishing?", search_function=search_with(CYBER_FACTUAL))
        result_data = response.results[0].to_dict()
        self.assertNotIn("page", result_data)
        self.assertNotIn("section", result_data)

    def test_empty_knowledge_base(self) -> None:
        response = retrieve("What is phishing?", search_function=search_with())
        self.assertEqual(response.status, "empty_knowledge_base")
        self.assertEqual(response.results, ())

    def test_ambiguous_query_skips_search(self) -> None:
        def failing_search(query: str, top_k: int | None) -> list[dict]:
            raise AssertionError("Search must not run for an ambiguous query")

        response = retrieve("Explain this", search_function=failing_search)
        self.assertEqual(response.status, "clarification_required")
        self.assertEqual(response.results, ())


if __name__ == "__main__":
    unittest.main()
