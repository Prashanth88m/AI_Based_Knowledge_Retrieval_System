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

    def test_diagnostics_record_raw_candidates_and_existing_decisions(self) -> None:
        response = retrieve(
            "What is phishing?",
            top_k=2,
            min_relevance_score=0.30,
            include_diagnostics=True,
            search_function=search_with(
                {
                    **CYBER_FACTUAL,
                    "chunk_id": "best",
                    "text": "A phishing message impersonates a trusted sender.",
                    "distance": 0.10,
                },
                {
                    **CYBER_FACTUAL,
                    "chunk_id": "duplicate",
                    "text": " A phishing message impersonates a trusted sender. ",
                    "distance": 0.15,
                },
                {
                    **CYBER_FACTUAL,
                    "chunk_id": "near-duplicate",
                    "text": "A phishing message impersonates a trusted sender!",
                    "distance": 0.12,
                },
                {
                    **CYBER_FACTUAL,
                    "chunk_id": "below-threshold",
                    "text": "Unrelated passage.",
                    "distance": 0.80,
                },
                {
                    **CYBER_FACTUAL,
                    "chunk_id": "not-selected",
                    "text": "Phishing can also use deceptive links.",
                    "distance": 0.20,
                },
                {
                    **CYBER_FACTUAL,
                    "chunk_id": "selection-limit",
                    "text": "Phishing can steal account credentials.",
                    "distance": 0.25,
                },
            ),
        )

        self.assertEqual(
            [result.chunk_id for result in response.results],
            ["best", "not-selected"],
        )
        decisions = {
            item.chunk_id: item
            for item in response.candidate_diagnostics
        }
        self.assertEqual(len(decisions), 6)
        self.assertEqual(decisions["best"].decision, "selected")
        self.assertEqual(decisions["best"].selected_rank, 1)
        self.assertEqual(decisions["duplicate"].decision, "duplicate_content")
        self.assertEqual(decisions["duplicate"].duplicate_of_chunk_id, "best")
        self.assertEqual(decisions["near-duplicate"].decision, "near_duplicate")
        self.assertEqual(
            decisions["below-threshold"].decision,
            "below_min_relevance",
        )
        self.assertEqual(decisions["not-selected"].decision, "selected")
        self.assertEqual(decisions["not-selected"].selected_rank, 2)
        self.assertEqual(decisions["selection-limit"].decision, "not_selected")
        self.assertIn("maximum result count", decisions["selection-limit"].reason)
        self.assertIn("retrieved_text", decisions["best"].to_dict())

    def test_category_query_expands_top_k_for_complementary_chunks(self) -> None:
        response = retrieve(
            "What are the types of machine learning?",
            top_k=1,
            min_relevance_score=0.30,
            search_function=search_with(
                {
                    "chunk_id": "supervised",
                    "source": "machine_learning.txt",
                    "chunk_index": 0,
                    "text": "Supervised learning uses labelled examples to train a model.",
                    "distance": 0.10,
                },
                {
                    "chunk_id": "unsupervised",
                    "source": "machine_learning.txt",
                    "chunk_index": 1,
                    "text": "Unsupervised learning discovers patterns in unlabelled examples.",
                    "distance": 0.12,
                },
                {
                    "chunk_id": "reinforcement",
                    "source": "machine_learning.txt",
                    "chunk_index": 2,
                    "text": "Reinforcement learning improves with reward-based feedback.",
                    "distance": 0.14,
                },
                {
                    "chunk_id": "unrelated",
                    "source": "unrelated.txt",
                    "chunk_index": 0,
                    "text": "A recipe describes how to bake bread.",
                    "distance": 0.80,
                },
            ),
        )

        self.assertEqual(
            [result.chunk_id for result in response.results],
            ["supervised", "unsupervised", "reinforcement"],
        )
        self.assertTrue(all(result.relevance_score >= 0.30 for result in response.results))
        self.assertEqual(response.results[1].source_document, "machine_learning.txt")
        self.assertEqual(response.results[1].chunk_index, 1)

    def test_category_query_keeps_its_complete_adjacent_section(self) -> None:
        response = retrieve(
            "What are the types of machine learning?",
            top_k=1,
            search_function=search_with(
                {
                    "chunk_id": "ml-types",
                    "source": "machine_learning.txt",
                    "chunk_index": 0,
                    "text": (
                        "Machine Learning is divided into three major categories: "
                        "supervised learning, unsupervised learning and reinforcement learning."
                    ),
                    "distance": 0.20,
                },
                {
                    "chunk_id": "ml-supervised",
                    "source": "machine_learning.txt",
                    "chunk_index": 1,
                    "text": (
                        "Supervised Learning: Supervised learning uses labelled datasets. "
                        "Unsupervised Learning: Unsupervised learning finds patterns."
                    ),
                    "distance": 0.40,
                },
                {
                    "chunk_id": "ml-reinforcement",
                    "source": "machine_learning.txt",
                    "chunk_index": 2,
                    "text": (
                        "Reinforcement Learning: Reinforcement learning uses rewards "
                        "and penalties."
                    ),
                    "distance": 0.45,
                },
                {
                    "chunk_id": "nlp",
                    "source": "artificial_intelligence.txt",
                    "chunk_index": 1,
                    "text": "Natural language processing enables computers to understand language.",
                    "distance": 0.10,
                },
            ),
        )

        self.assertEqual(
            [result.chunk_id for result in response.results],
            ["ml-types", "ml-supervised", "ml-reinforcement"],
        )

    def test_definition_query_prefers_direct_definition_over_related_background(self) -> None:
        response = retrieve(
            "What is machine learning?",
            search_function=search_with(
                {
                    "chunk_id": "ml-definition",
                    "source": "machine_learning.txt",
                    "chunk_index": 0,
                    "text": (
                        "Machine learning is a branch of artificial intelligence "
                        "that learns patterns from data."
                    ),
                    "distance": 0.25,
                },
                {
                    "chunk_id": "nlp-background",
                    "source": "artificial_intelligence.txt",
                    "chunk_index": 1,
                    "text": (
                        "Natural Language Processing is a field of artificial "
                        "intelligence that processes human language."
                    ),
                    "distance": 0.10,
                },
            ),
        )

        self.assertEqual([result.chunk_id for result in response.results], ["ml-definition"])

    def test_near_duplicate_chunks_do_not_displace_other_relevant_results(self) -> None:
        response = retrieve(
            "Explain machine learning models.",
            top_k=2,
            search_function=search_with(
                {
                    "chunk_id": "duplicate-a",
                    "source": "machine_learning.txt",
                    "chunk_index": 0,
                    "text": "Machine learning models identify patterns in data.",
                    "distance": 0.10,
                },
                {
                    "chunk_id": "duplicate-b",
                    "source": "machine_learning.txt",
                    "chunk_index": 1,
                    "text": "Machine learning models identify patterns in data!",
                    "distance": 0.11,
                },
                {
                    "chunk_id": "complementary",
                    "source": "machine_learning.txt",
                    "chunk_index": 2,
                    "text": "Models learn from examples and generalize to new data.",
                    "distance": 0.15,
                },
            ),
        )

        self.assertEqual(
            [result.chunk_id for result in response.results],
            ["duplicate-a", "complementary"],
        )

    def test_metadata_is_preserved_only_when_available(self) -> None:
        metadata = {
            "heading_path": ["Security", "Threats"],
            "paragraph_positions": [4],
        }
        response = retrieve(
            "What is phishing?",
            search_function=search_with({
                **CYBER_FACTUAL,
                "page": 4,
                "section": "Threats",
                "metadata": metadata,
            }),
            include_diagnostics=True,
        )
        self.assertEqual(response.results[0].to_dict()["page"], 4)
        self.assertEqual(response.results[0].to_dict()["section"], "Threats")
        self.assertEqual(response.results[0].to_dict()["metadata"], metadata)
        self.assertEqual(
            response.candidate_diagnostics[0].to_dict()["metadata"],
            metadata,
        )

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
