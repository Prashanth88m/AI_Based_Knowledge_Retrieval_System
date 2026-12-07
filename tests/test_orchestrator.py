"""Unit tests for M2.4 sequential orchestration."""

import os
import unittest
from unittest.mock import patch

from src.orchestrator import orchestrate_query
from src.retrieval_agent import retrieve


CYBERSECURITY_CANDIDATE = {
    "chunk_id": "cyber-1",
    "source": "cybersecurity.txt",
    "chunk_index": 2,
    "page": 3,
    "section": "Security principles",
    "text": "The CIA triad consists of confidentiality, integrity, and availability.",
    "distance": 0.1,
}

MACHINE_LEARNING_CANDIDATE = {
    "chunk_id": "ml-1",
    "source": "machine_learning.txt",
    "chunk_index": 4,
    "text": "Supervised learning uses labelled data to train a model.",
    "distance": 0.12,
}


def retrieval_for(*candidates: dict):
    def run(query: str, top_k: int, min_relevance_score: float):
        return retrieve(
            query,
            top_k=top_k,
            min_relevance_score=min_relevance_score,
            search_function=lambda _query, _limit: list(candidates),
        )

    return run


class OrchestratorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.no_provider = patch.dict(os.environ, {"NEXUS_LLM_API_KEY": ""})
        self.no_provider.start()
        self.addCleanup(self.no_provider.stop)

    def test_complete_factual_pipeline_returns_answer_and_sources(self) -> None:
        response = orchestrate_query(
            "What is the CIA triad in cybersecurity?",
            retrieval_function=retrieval_for(CYBERSECURITY_CANDIDATE),
        )

        self.assertEqual(response.processing_status, "completed_with_fallback")
        self.assertEqual(response.query_understanding.query_type, "factual")
        self.assertIn("confidentiality", response.generated_answer.lower())
        self.assertEqual(response.sources[0].chunk_id, "cyber-1")

    def test_ambiguous_query_stops_before_generation(self) -> None:
        def unexpected_generation(*_args, **_kwargs):
            raise AssertionError("Generation must not run for an ambiguous query")

        response = orchestrate_query(
            "Explain this",
            generation_function=unexpected_generation,
        )

        self.assertEqual(response.processing_status, "clarification_required")
        self.assertIsNone(response.response_generation)
        self.assertEqual(response.retrieval_results, ())

    def test_unavailable_query_stops_with_insufficient_evidence(self) -> None:
        unrelated = {
            **MACHINE_LEARNING_CANDIDATE,
            "distance": 0.91,
            "text": "Machine learning models use labelled training data.",
        }
        response = orchestrate_query(
            "What are the seven wonders of the world?",
            retrieval_function=retrieval_for(unrelated),
        )

        self.assertEqual(response.processing_status, "no_evidence")
        self.assertIn("does not contain enough", response.generated_answer.lower())
        self.assertEqual(response.sources, ())

    def test_low_confidence_generation_is_marked_in_pipeline_status(self) -> None:
        weak_candidate = {
            **CYBERSECURITY_CANDIDATE,
            "chunk_id": "weak-1",
            "distance": 0.62,
            "text": "The passage discusses a topic unrelated to the question.",
        }
        response = orchestrate_query(
            "What is the CIA triad in cybersecurity?",
            retrieval_function=retrieval_for(weak_candidate),
        )

        self.assertEqual(response.processing_status, "low_confidence")
        self.assertEqual(response.response_generation.confidence_level, "low")
        self.assertIn("may not be enough", response.generated_answer)

    def test_retrieval_settings_are_passed_to_existing_agent(self) -> None:
        received = {}

        def fake_retrieval(query, top_k, min_relevance_score):
            received.update(
                query=query,
                top_k=top_k,
                min_relevance_score=min_relevance_score,
            )
            return retrieve(
                query,
                top_k=top_k,
                min_relevance_score=min_relevance_score,
                search_function=lambda _query, _limit: [CYBERSECURITY_CANDIDATE],
            )

        orchestrate_query(
            "What is the CIA triad?",
            top_k=5,
            min_relevance_score=0.55,
            retrieval_function=fake_retrieval,
        )

        self.assertEqual(received["query"], "What is the CIA triad?")
        self.assertEqual(received["top_k"], 5)
        self.assertEqual(received["min_relevance_score"], 0.55)

    def test_retrieval_failure_is_returned_as_structured_error(self) -> None:
        def failed_retrieval(*_args, **_kwargs):
            raise RuntimeError("internal detail that should not reach the user")

        response = orchestrate_query(
            "What is phishing?",
            retrieval_function=failed_retrieval,
        )

        self.assertEqual(response.processing_status, "error")
        self.assertEqual(response.error_info.stage, "retrieval")
        self.assertEqual(response.error_info.code, "RuntimeError")
        self.assertNotIn("internal detail", response.error_info.message)
        self.assertIsNone(response.generated_answer)

    def test_generation_failure_preserves_retrieval_results(self) -> None:
        def failed_generation(*_args, **_kwargs):
            raise RuntimeError("generation detail")

        response = orchestrate_query(
            "What is the CIA triad?",
            retrieval_function=retrieval_for(CYBERSECURITY_CANDIDATE),
            generation_function=failed_generation,
        )

        self.assertEqual(response.processing_status, "error")
        self.assertEqual(len(response.retrieval_results), 1)
        self.assertEqual(response.error_info.stage, "response_generation")

    def test_serialized_response_has_consistent_fields(self) -> None:
        response = orchestrate_query(
            "What is supervised learning?",
            retrieval_function=retrieval_for(MACHINE_LEARNING_CANDIDATE),
        )
        data = response.to_dict()

        self.assertEqual(data["original_query"], "What is supervised learning?")
        self.assertEqual(data["query_classification"], "factual")
        self.assertIn("classification_confidence", data)
        self.assertEqual(len(data["retrieval_results"]), 1)
        self.assertIsInstance(data["generated_answer"], str)
        self.assertIsInstance(data["answer_confidence"], float)
        self.assertEqual(len(data["sources"]), 1)
        self.assertIn("processing_status", data)
        self.assertIsNone(data["error_info"])


if __name__ == "__main__":
    unittest.main()
