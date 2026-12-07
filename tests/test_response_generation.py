"""Unit tests for grounded M2.3 response generation."""

import os
import unittest
from unittest.mock import patch

from src.query_understanding import understand_query
from src.response_generation import (
    NO_EVIDENCE_ANSWER,
    LLMProviderError,
    generate_response,
)
from src.retrieval_agent import RetrievalResult


CYBERSECURITY_PASSAGE = RetrievalResult(
    original_query="What is the CIA triad in cybersecurity?",
    source_document="cybersecurity.txt",
    chunk_id="cyber-1",
    retrieved_text=(
        "The CIA triad consists of confidentiality, integrity, and availability. "
        "These principles guide information security."
    ),
    cosine_distance=0.1,
    relevance_score=0.9,
    chunk_index=2,
    page=3,
    section="Security principles",
)

SUPERVISED_PASSAGE = RetrievalResult(
    original_query="What is the difference between supervised and unsupervised learning?",
    source_document="machine_learning.txt",
    chunk_id="ml-1",
    retrieved_text="Supervised learning uses labelled data to train a model.",
    cosine_distance=0.12,
    relevance_score=0.88,
    chunk_index=4,
)

UNSUPERVISED_PASSAGE = RetrievalResult(
    original_query="What is the difference between supervised and unsupervised learning?",
    source_document="machine_learning.txt",
    chunk_id="ml-2",
    retrieved_text="Unsupervised learning finds patterns in unlabelled data.",
    cosine_distance=0.16,
    relevance_score=0.84,
    chunk_index=5,
)


class ResponseGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.no_provider = patch.dict(os.environ, {"NEXUS_LLM_API_KEY": ""})
        self.no_provider.start()
        self.addCleanup(self.no_provider.stop)

    def test_factual_answer_uses_retrieved_sentence(self) -> None:
        result = generate_response(
            "What is the CIA triad in cybersecurity?",
            understand_query("What is the CIA triad in cybersecurity?"),
            [CYBERSECURITY_PASSAGE],
        )

        self.assertIn("The CIA triad consists of confidentiality", result.answer)
        self.assertEqual(result.generation_mode, "extractive_fallback")

    def test_procedural_answer_preserves_source_order(self) -> None:
        passage = RetrievalResult(
            original_query="What steps are involved in training a machine learning model?",
            source_document="machine_learning.txt",
            chunk_id="ml-steps",
            retrieved_text=(
                "Prepare the data. Select an algorithm. Fit the model and evaluate it."
            ),
            cosine_distance=0.1,
            relevance_score=0.9,
        )
        result = generate_response(
            "What steps are involved in training a machine learning model?",
            "procedural",
            [passage],
        )

        self.assertIn("- Prepare the data.", result.answer)
        self.assertIn("- Select an algorithm.", result.answer)
        self.assertLess(
            result.answer.index("- Prepare the data."),
            result.answer.index("- Select an algorithm."),
        )

    def test_comparative_answer_uses_both_retrieved_passages(self) -> None:
        result = generate_response(
            "What is the difference between supervised and unsupervised learning?",
            "comparative",
            [SUPERVISED_PASSAGE, UNSUPERVISED_PASSAGE],
        )

        self.assertIn("Supervised learning uses labelled data", result.answer)
        self.assertIn("Unsupervised learning finds patterns", result.answer)
        self.assertIn("- ", result.answer)

    def test_no_result_returns_insufficient_evidence_without_calling_provider(self) -> None:
        with patch("src.response_generation._call_llm") as call_llm:
            result = generate_response("What is phishing?", "factual", [])

        self.assertEqual(result.answer, NO_EVIDENCE_ANSWER)
        self.assertEqual(result.generation_mode, "none")
        self.assertEqual(result.confidence_score, 0.0)
        call_llm.assert_not_called()

    def test_invalid_query_classification_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "valid query classification"):
            generate_response(
                "What is the CIA triad?",
                {},
                [CYBERSECURITY_PASSAGE],
            )

    def test_low_relevance_is_labelled_and_qualified(self) -> None:
        weak_passage = RetrievalResult(
            original_query="What are the seven wonders of the world?",
            source_document="unrelated.txt",
            chunk_id="weak-1",
            retrieved_text="The document discusses machine learning algorithms.",
            cosine_distance=0.62,
            relevance_score=0.38,
        )
        result = generate_response(
            "What are the seven wonders of the world?",
            "factual",
            [weak_passage],
        )

        self.assertEqual(result.confidence_level, "low")
        self.assertEqual(result.status, "low_confidence")
        self.assertIn("may not be enough", result.answer)

    def test_source_attribution_preserves_only_available_metadata(self) -> None:
        result = generate_response(
            "What is the CIA triad?",
            "factual",
            [CYBERSECURITY_PASSAGE, SUPERVISED_PASSAGE],
        )
        cyber_source = result.sources[0].to_dict()
        ml_source = result.sources[1].to_dict()

        self.assertEqual(cyber_source["evidence_id"], "E01")
        self.assertEqual(cyber_source["source_document"], "cybersecurity.txt")
        self.assertEqual(cyber_source["chunk_id"], "cyber-1")
        self.assertEqual(cyber_source["relevance_score"], 0.9)
        self.assertEqual(cyber_source["page"], 3)
        self.assertEqual(cyber_source["section"], "Security principles")
        self.assertIsNone(ml_source["page"])
        self.assertIsNone(ml_source["section"])

    def test_missing_source_metadata_is_not_fabricated(self) -> None:
        result = generate_response(
            "What is the CIA triad?",
            "factual",
            [
                {
                    "text": "The CIA triad consists of confidentiality, integrity, and availability.",
                    "chunk_id": "cyber-1",
                    "relevance_score": 0.9,
                }
            ],
        )

        self.assertIsNone(result.sources[0].source_document)
        self.assertEqual(result.sources[0].chunk_id, "cyber-1")

    def test_unsupported_provider_claim_uses_extractable_evidence_instead(self) -> None:
        with patch.dict(
            os.environ,
            {
                "NEXUS_LLM_API_KEY": "test-secret",
                "NEXUS_LLM_PROVIDER": "openai_compatible",
            },
        ), patch(
            "src.response_generation._call_llm",
            return_value="The moon is made of cheese.",
        ):
            result = generate_response(
                "What is the CIA triad in cybersecurity?",
                "factual",
                [CYBERSECURITY_PASSAGE],
            )

        self.assertEqual(result.generation_mode, "extractive_fallback")
        self.assertEqual(result.error_code, "unsupported_output")
        self.assertNotIn("moon", result.answer.lower())
        self.assertIn("confidentiality", result.answer)

    def test_unsupported_negation_is_rejected(self) -> None:
        with patch.dict(
            os.environ,
            {
                "NEXUS_LLM_API_KEY": "test-secret",
                "NEXUS_LLM_PROVIDER": "openai_compatible",
            },
        ), patch(
            "src.response_generation._call_llm",
            return_value="The CIA triad does not include confidentiality.",
        ):
            result = generate_response(
                "What is the CIA triad in cybersecurity?",
                "factual",
                [CYBERSECURITY_PASSAGE],
            )

        self.assertEqual(result.generation_mode, "extractive_fallback")
        self.assertEqual(result.error_code, "unsupported_output")
        self.assertNotIn("does not include", result.answer.lower())
        self.assertIn("confidentiality", result.answer)

    def test_unsupported_term_is_rejected_despite_context_overlap(self) -> None:
        with patch.dict(
            os.environ,
            {
                "NEXUS_LLM_API_KEY": "test-secret",
                "NEXUS_LLM_PROVIDER": "openai_compatible",
            },
        ), patch(
            "src.response_generation._call_llm",
            return_value="The CIA triad consists of cheese.",
        ):
            result = generate_response(
                "What is the CIA triad in cybersecurity?",
                "factual",
                [CYBERSECURITY_PASSAGE],
            )

        self.assertEqual(result.generation_mode, "extractive_fallback")
        self.assertNotIn("cheese", result.answer.lower())

    def test_provider_failure_uses_fallback_without_exposing_key(self) -> None:
        secret = "never-display-this-test-key"
        with patch.dict(
            os.environ,
            {
                "NEXUS_LLM_API_KEY": secret,
                "NEXUS_LLM_PROVIDER": "openai_compatible",
            },
        ), patch(
            "src.response_generation._call_llm",
            side_effect=LLMProviderError("http_401", "LLM provider returned HTTP 401."),
        ):
            result = generate_response(
                "What is the CIA triad?",
                "factual",
                [CYBERSECURITY_PASSAGE],
            )

        self.assertEqual(result.generation_mode, "extractive_fallback")
        self.assertEqual(result.error_code, "http_401")
        self.assertNotIn(secret, str(result.to_dict()))

    def test_valid_llm_answer_is_distinguished_from_fallback(self) -> None:
        answer = (
            "The CIA triad consists of confidentiality, integrity, and availability."
        )
        with patch.dict(
            os.environ,
            {
                "NEXUS_LLM_API_KEY": "test-secret",
                "NEXUS_LLM_PROVIDER": "openai_compatible",
            },
        ), patch("src.response_generation._call_llm", return_value=answer):
            result = generate_response(
                "What is the CIA triad?",
                "factual",
                [CYBERSECURITY_PASSAGE],
            )

        self.assertEqual(result.answer, answer)
        self.assertEqual(result.generation_mode, "llm")
        self.assertIsNone(result.error_code)

    def test_empty_provider_answer_uses_extractive_fallback(self) -> None:
        with patch.dict(
            os.environ,
            {
                "NEXUS_LLM_API_KEY": "test-secret",
                "NEXUS_LLM_PROVIDER": "openai_compatible",
            },
        ), patch("src.response_generation._call_llm", return_value="  "):
            result = generate_response(
                "What is the CIA triad?",
                "factual",
                [CYBERSECURITY_PASSAGE],
            )

        self.assertEqual(result.generation_mode, "extractive_fallback")
        self.assertEqual(result.error_code, "unsupported_output")
        self.assertIn("confidentiality", result.answer)


if __name__ == "__main__":
    unittest.main()
