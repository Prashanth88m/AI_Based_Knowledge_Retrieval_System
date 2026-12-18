"""Unit tests for grounded M2.3 response generation."""

import os
import unittest
from unittest.mock import patch

from src.query_understanding import understand_query
from src.response_generation import (
    NO_EVIDENCE_ANSWER,
    LLMProviderError,
    _query_topic_terms,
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
    metadata={
        "heading_path": ["Security principles"],
        "paragraph_positions": [2],
    },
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

TRANSIT_HEADERS = [
    "period",
    "district",
    "service",
    "boardings",
    "on_time_percent",
    "change",
]


def _transit_passage(
    query: str,
    chunk_id: str,
    rows: list[list[str]],
    row_positions: list[int],
) -> RetrievalResult:
    lines = [
        " ; ".join(
            f"{header}: {value}" for header, value in zip(TRANSIT_HEADERS, row)
        )
        for row in rows
    ]
    return RetrievalResult(
        original_query=query,
        source_document="regional_transit_metrics.csv",
        chunk_id=chunk_id,
        retrieved_text="\n".join(lines),
        cosine_distance=0.1,
        relevance_score=0.9,
        chunk_index=row_positions[0],
        metadata={
            "block_types": ["table_row"],
            "table_index": 0,
            "column_headers": TRANSIT_HEADERS,
            "cell_values": rows,
            "row_positions": row_positions,
        },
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
        self.assertTrue(result.answer.startswith("The CIA triad consists"))

    def test_category_answer_collects_complementary_passages(self) -> None:
        passages = [
            RetrievalResult(
                original_query="What are the types of machine learning?",
                source_document="machine_learning.txt",
                chunk_id="ml-supervised",
                retrieved_text=(
                    "Supervised learning uses labelled data to train a model."
                ),
                cosine_distance=0.1,
                relevance_score=0.9,
                chunk_index=0,
            ),
            RetrievalResult(
                original_query="What are the types of machine learning?",
                source_document="machine_learning.txt",
                chunk_id="ml-unsupervised",
                retrieved_text=(
                    "Unsupervised learning discovers patterns in unlabelled data."
                ),
                cosine_distance=0.12,
                relevance_score=0.88,
                chunk_index=1,
            ),
            RetrievalResult(
                original_query="What are the types of machine learning?",
                source_document="machine_learning.txt",
                chunk_id="ml-reinforcement",
                retrieved_text=(
                    "Reinforcement learning improves through reward-based feedback."
                ),
                cosine_distance=0.14,
                relevance_score=0.86,
                chunk_index=2,
            ),
        ]
        result = generate_response(
            "What are the types of machine learning?",
            "factual",
            passages,
        )

        self.assertIn("Supervised learning", result.answer)
        self.assertIn("Unsupervised learning", result.answer)
        self.assertIn("Reinforcement learning", result.answer)
        self.assertTrue(result.answer.startswith("- Supervised learning"))

    def test_category_answer_uses_general_structural_evidence(self) -> None:
        passage = RetrievalResult(
            original_query="What are the three principles of safe storage?",
            source_document="storage.txt",
            chunk_id="storage-principles",
            retrieved_text=(
                "A safe storage policy consists of three principles. "
                "Access: Restrict access to authorized users. "
                "Retention: Keep records only for the required period. "
                "Disposal: Remove records securely after retention ends."
            ),
            cosine_distance=0.1,
            relevance_score=0.9,
        )

        result = generate_response(
            "What are the three principles of safe storage?",
            "factual",
            [passage],
        )

        self.assertIn("A safe storage policy consists of three principles.", result.answer)
        self.assertIn("Restrict access to authorized users.", result.answer)
        self.assertIn("Keep records only for the required period.", result.answer)
        self.assertIn("Remove records securely after retention ends.", result.answer)

    def test_near_duplicate_sentences_are_removed(self) -> None:
        passage = RetrievalResult(
            original_query="Explain machine learning models.",
            source_document="machine_learning.txt",
            chunk_id="ml-duplicates",
            retrieved_text=(
                "Machine learning models identify patterns in data. "
                "Machine learning models identify patterns in data!"
            ),
            cosine_distance=0.1,
            relevance_score=0.9,
        )
        result = generate_response(
            "Explain machine learning models.",
            "factual",
            [passage],
        )

        self.assertEqual(result.answer.count("Machine learning models identify"), 1)

    def test_detailed_subject_explanation_excludes_other_categories(self) -> None:
        query = "Explain supervised learning in more detail."
        passages = [
            RetrievalResult(
                original_query=query,
                source_document="machine_learning.txt",
                chunk_id="ml-supervised",
                retrieved_text=(
                    "Supervised Learning: Supervised learning uses labelled datasets "
                    "to train a model. Each training example contains input information "
                    "and a known target output. For example, an email classification "
                    "system can learn from previously labelled emails to identify "
                    "whether a new email is spam or legitimate. Common supervised "
                    "learning algorithms include Linear Regression, Logistic "
                    "Regression, Decision Trees, Random Forest and Support Vector "
                    "Machines. Unsupervised Learning: Unsupervised learning works "
                    "with datasets that do not contain predefined output labels."
                ),
                cosine_distance=0.1,
                relevance_score=0.94,
                chunk_index=1,
            ),
            RetrievalResult(
                original_query=query,
                source_document="machine_learning.txt",
                chunk_id="ml-introduction",
                retrieved_text=(
                    "Machine Learning is commonly divided into three major categories: "
                    "supervised learning, unsupervised learning and reinforcement "
                    "learning."
                ),
                cosine_distance=0.18,
                relevance_score=0.86,
                chunk_index=0,
            ),
        ]

        result = generate_response(query, "factual", passages)

        self.assertIn("Supervised learning uses labelled datasets", result.answer)
        self.assertIn("For example, an email classification system", result.answer)
        self.assertIn("Linear Regression", result.answer)
        self.assertIn("Support Vector Machines", result.answer)
        self.assertNotIn(
            "does not contain predefined output labels",
            result.answer.casefold(),
        )
        self.assertNotIn("supervised learning and reinforcement learning", result.answer)

    def test_incomplete_sentence_fragment_is_not_used_as_answer_evidence(self) -> None:
        result = generate_response(
            "Explain supervised learning in more detail.",
            "factual",
            [
                RetrievalResult(
                    original_query="Explain supervised learning in more detail.",
                    source_document="machine_learning.txt",
                    chunk_id="ml-fragment",
                    retrieved_text="supervised learning and reinforcement learning.",
                    cosine_distance=0.1,
                    relevance_score=0.95,
                )
            ],
        )

        self.assertEqual(result.answer, NO_EVIDENCE_ANSWER)
        self.assertEqual(result.status, "insufficient_evidence")

    def test_csv_trend_answer_includes_all_rows_in_explicit_range(self) -> None:
        query = "How did Harbor Ferry boardings change from Q1 through Q4?"
        passage = _transit_passage(
            query,
            "harbor-metrics",
            [
                ["Q1", "Harbor", "Ferry", "18200", "91", "Added a morning departure"],
                ["Q2", "Harbor", "Ferry", "19600", "93", "Added a morning departure"],
                ["Q3", "Harbor", "Ferry", "21100", "92", "Added a morning departure"],
                ["Q4", "Harbor", "Ferry", "20700", "94", "Added a morning departure"],
            ],
            [1, 2, 3, 4],
        )

        result = generate_response(
            query,
            understand_query(query),
            [passage],
            include_diagnostics=True,
        )

        for boardings in ("18200", "19600", "21100", "20700"):
            self.assertIn(boardings, result.answer)
        self.assertNotIn("Hill", result.answer)
        self.assertEqual(len(result.diagnostics.selected_sentences), 4)
        self.assertNotIn("on_time_percent", result.answer)
        self.assertNotIn("change:", result.answer)
        self.assertEqual(
            [source.chunk_id for source in result.sources],
            ["harbor-metrics"],
        )

    def test_csv_comparison_selects_requested_period_and_both_services(self) -> None:
        query = "Compare the Q4 on-time percentages for Harbor Ferry and Hill Shuttle."
        harbor = _transit_passage(
            query,
            "harbor-metrics",
            [
                ["Q1", "Harbor", "Ferry", "18200", "91", "Added a morning departure"],
                ["Q4", "Harbor", "Ferry", "20700", "94", "Added a morning departure"],
            ],
            [1, 4],
        )
        hill = _transit_passage(
            query,
            "hill-metrics",
            [
                ["Q3", "Hill", "Shuttle", "14000", "90", "Adjusted transfer timing"],
                ["Q4", "Hill", "Shuttle", "14500", "92", "Adjusted transfer timing"],
            ],
            [5, 6],
        )

        result = generate_response(
            query,
            understand_query(query),
            [harbor, hill],
            include_diagnostics=True,
        )

        self.assertIn("94", result.answer)
        self.assertIn("92", result.answer)
        self.assertNotIn("Q1", result.answer)
        self.assertNotIn("Q3", result.answer)
        self.assertNotIn("boardings:", result.answer)
        self.assertNotIn("change:", result.answer)
        self.assertEqual(
            {source.chunk_id for source in result.sources},
            {"harbor-metrics", "hill-metrics"},
        )
        self.assertEqual(
            {sentence.chunk_id for sentence in result.diagnostics.selected_sentences},
            {"harbor-metrics", "hill-metrics"},
        )

    def test_table_evidence_does_not_answer_an_unrelated_question(self) -> None:
        query = "What is the average surface temperature of Europa?"
        passage = _transit_passage(
            query,
            "transit-metrics",
            [["Q4", "Harbor", "Ferry", "20700", "94", "Added a morning departure"]],
            [4],
        )

        result = generate_response(query, understand_query(query), [passage])

        self.assertEqual(result.answer, NO_EVIDENCE_ANSWER)
        self.assertEqual(result.status, "insufficient_evidence")

    def test_repeated_term_overlap_does_not_inflate_answer_coverage(self) -> None:
        query = "Explain the CIA triad, information security, and encryption."
        passage = RetrievalResult(
            original_query=query,
            source_document="security.txt",
            chunk_id="security-overlap",
            retrieved_text=(
                "The CIA triad is a foundational information security framework. "
                "Information security guidance often describes the CIA triad as "
                "a framework for protecting data."
            ),
            cosine_distance=0.1,
            relevance_score=0.9,
        )

        result = generate_response(
            query,
            understand_query(query),
            [passage],
            include_diagnostics=True,
        )

        self.assertEqual(result.diagnostics.answer_coverage, 0.8)

    def test_headings_and_metadata_are_not_returned_as_answer_content(self) -> None:
        passage = RetrievalResult(
            original_query="Define machine learning.",
            source_document="machine_learning.pdf",
            chunk_id="ml-heading",
            retrieved_text=(
                "Chapter 1: Introduction\nPage 4\nMachine Learning Overview\n"
                "Machine learning is a field that enables systems to learn patterns from data."
            ),
            cosine_distance=0.1,
            relevance_score=0.9,
            section="Overview",
        )
        result = generate_response(
            "Define machine learning.",
            "factual",
            [passage],
        )

        self.assertEqual(
            result.answer,
            "Machine learning is a field that enables systems to learn patterns from data.",
        )
        self.assertNotIn("Chapter 1", result.answer)
        self.assertNotIn("Page 4", result.answer)
        self.assertNotIn("Overview", result.answer)

    def test_definition_is_ordered_before_lower_priority_context(self) -> None:
        result = generate_response(
            "Define machine learning.",
            "factual",
            [
                RetrievalResult(
                    original_query="Define machine learning.",
                    source_document="machine_learning.txt",
                    chunk_id="ml-context",
                    retrieved_text=(
                        "Machine learning is used in many applications. "
                        "The field includes models for prediction."
                    ),
                    cosine_distance=0.1,
                    relevance_score=0.95,
                ),
                RetrievalResult(
                    original_query="Define machine learning.",
                    source_document="machine_learning.txt",
                    chunk_id="ml-definition",
                    retrieved_text=(
                        "Machine learning is a method that enables computers to learn from data."
                    ),
                    cosine_distance=0.2,
                    relevance_score=0.8,
                ),
            ],
        )

        self.assertTrue(result.answer.startswith("Machine learning is a method"))
        self.assertLess(
            result.answer.index("Machine learning is a method"),
            result.answer.index("Machine learning is used"),
        )

    def test_definition_uses_relevant_evidence_for_answer_and_confidence(self) -> None:
        definition = RetrievalResult(
            original_query="What is machine learning?",
            source_document="machine_learning.txt",
            chunk_id="ml-definition",
            retrieved_text=(
                "Machine learning is a branch of artificial intelligence that "
                "enables computers to learn patterns from data."
            ),
            cosine_distance=0.25,
            relevance_score=0.75,
        )
        nlp_background = RetrievalResult(
            original_query="What is machine learning?",
            source_document="nlp.txt",
            chunk_id="nlp-background",
            retrieved_text=(
                "Natural Language Processing is a field of artificial intelligence "
                "that processes human language."
            ),
            cosine_distance=0.05,
            relevance_score=0.95,
        )
        result = generate_response(
            "What is machine learning?",
            "factual",
            [definition, nlp_background],
        )

        self.assertTrue(result.answer.startswith("Machine learning is a branch"))
        self.assertNotIn("natural language processing", result.answer.lower())
        self.assertEqual([source.chunk_id for source in result.sources], ["ml-definition"])
        self.assertEqual(result.confidence_score, 0.75)

    def test_request_modifiers_are_not_treated_as_topic_terms(self) -> None:
        topic_terms = _query_topic_terms(
            "Explain supervised learning in more detail."
        )

        self.assertEqual(topic_terms, {"supervised", "learning"})
        self.assertNotIn("more", topic_terms)
        self.assertNotIn("detail", topic_terms)

    def test_genuine_topic_terms_remain_in_answer_coverage(self) -> None:
        topic_terms = _query_topic_terms(
            "Explain network security and encryption in detail."
        )

        self.assertEqual(
            topic_terms,
            {"network", "security", "encryption"},
        )

    def test_diagnostics_separate_considered_evidence_from_selected_sentences(self) -> None:
        result = generate_response(
            "What is the CIA triad?",
            "factual",
            [CYBERSECURITY_PASSAGE],
            include_diagnostics=True,
        )

        diagnostic = result.to_diagnostic_dict()
        selection = diagnostic["evidence_selection"]
        confidence = diagnostic["confidence"]
        self.assertEqual(
            [item["chunk_id"] for item in selection["considered_passages"]],
            ["cyber-1"],
        )
        self.assertEqual(
            [item["chunk_id"] for item in selection["selected_passages"]],
            ["cyber-1"],
        )
        self.assertEqual(
            selection["selected_sentences"][0]["chunk_id"],
            "cyber-1",
        )
        self.assertEqual(confidence["mean_selected_passage_relevance"], 0.9)
        self.assertEqual(confidence["answer_coverage"], 1.0)
        self.assertFalse(confidence["is_probability"])
        self.assertEqual(diagnostic["citations"][0]["chunk_id"], "cyber-1")
        self.assertNotIn("diagnostics", result.to_dict())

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
            result = generate_response(
                "What is phishing?",
                "factual",
                [],
                include_diagnostics=True,
            )

        self.assertEqual(result.answer, NO_EVIDENCE_ANSWER)
        self.assertEqual(result.generation_mode, "none")
        self.assertEqual(result.confidence_score, 0.0)
        self.assertEqual(
            result.to_diagnostic_dict()["rejection_reason"],
            "no_retrieved_passages",
        )
        call_llm.assert_not_called()

    def test_metadata_only_passage_is_insufficient_evidence(self) -> None:
        metadata_passage = RetrievalResult(
            original_query="Define machine learning.",
            source_document="machine_learning.pdf",
            chunk_id="ml-metadata",
            retrieved_text="Chapter 2: Machine Learning\nPage 4",
            cosine_distance=0.1,
            relevance_score=0.9,
        )
        with patch("src.response_generation._call_llm") as call_llm:
            result = generate_response(
                "Define machine learning.",
                "factual",
                [metadata_passage],
                include_diagnostics=True,
            )

        self.assertEqual(result.answer, NO_EVIDENCE_ANSWER)
        self.assertEqual(result.generation_mode, "none")
        self.assertEqual(result.confidence_score, 0.0)
        self.assertEqual(result.status, "insufficient_evidence")
        diagnostic = result.to_diagnostic_dict()
        self.assertEqual(
            diagnostic["rejection_reason"],
            "no_extractable_answer_sentences",
        )
        self.assertEqual(
            diagnostic["evidence_selection"]["considered_passages"][0]["chunk_id"],
            "ml-metadata",
        )
        call_llm.assert_not_called()

    def test_configured_provider_can_answer_when_extractive_selection_fails(self) -> None:
        metadata_passage = RetrievalResult(
            original_query="Define machine learning.",
            source_document="machine_learning.pdf",
            chunk_id="ml-metadata",
            retrieved_text="Machine learning: patterns from data",
            cosine_distance=0.1,
            relevance_score=0.9,
        )
        answer = "Machine learning uses patterns from data."
        with patch.dict(
            os.environ,
            {
                "NEXUS_LLM_API_KEY": "test-secret",
                "NEXUS_LLM_PROVIDER": "openai_compatible",
            },
        ), patch(
            "src.response_generation._call_llm",
            return_value=answer,
        ) as call_llm:
            result = generate_response(
                "Define machine learning.",
                "factual",
                [metadata_passage],
                include_diagnostics=True,
            )

        call_llm.assert_called_once()
        self.assertEqual(result.answer, answer)
        self.assertEqual(result.generation_mode, "llm")
        self.assertEqual(result.status, "low_confidence")
        self.assertEqual(
            [source.chunk_id for source in result.sources],
            ["ml-metadata"],
        )
        self.assertEqual(
            result.to_diagnostic_dict()["evidence_selection"]["selected_passages"][0][
                "chunk_id"
            ],
            "ml-metadata",
        )

    def test_provider_failure_without_extractable_answer_returns_insufficient_evidence(
        self,
    ) -> None:
        metadata_passage = RetrievalResult(
            original_query="Define machine learning.",
            source_document="machine_learning.pdf",
            chunk_id="ml-metadata",
            retrieved_text="Chapter 2: Machine Learning\nPage 4",
            cosine_distance=0.1,
            relevance_score=0.9,
        )
        with patch.dict(
            os.environ,
            {
                "NEXUS_LLM_API_KEY": "test-secret",
                "NEXUS_LLM_PROVIDER": "openai_compatible",
            },
        ), patch(
            "src.response_generation._call_llm",
            side_effect=LLMProviderError("connection_error", "Provider unavailable."),
        ):
            result = generate_response(
                "Define machine learning.",
                "factual",
                [metadata_passage],
                include_diagnostics=True,
            )

        self.assertEqual(result.answer, NO_EVIDENCE_ANSWER)
        self.assertEqual(result.generation_mode, "none")
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertEqual(result.error_code, "connection_error")
        self.assertEqual(
            result.to_diagnostic_dict()["rejection_reason"],
            "no_extractable_answer_sentences",
        )

    def test_invalid_query_classification_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "valid query classification"):
            generate_response(
                "What is the CIA triad?",
                {},
                [CYBERSECURITY_PASSAGE],
            )

    def test_low_relevance_is_labelled_and_qualified(self) -> None:
        weak_passage = RetrievalResult(
            original_query="What is machine learning?",
            source_document="unrelated.txt",
            chunk_id="weak-1",
            retrieved_text="Machine learning is a method for learning patterns from data.",
            cosine_distance=0.62,
            relevance_score=0.38,
        )
        result = generate_response(
            "What is machine learning?",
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

        self.assertEqual(cyber_source["evidence_id"], "E01")
        self.assertEqual(cyber_source["source_document"], "cybersecurity.txt")
        self.assertEqual(cyber_source["chunk_id"], "cyber-1")
        self.assertEqual(cyber_source["relevance_score"], 0.9)
        self.assertEqual(cyber_source["page"], 3)
        self.assertEqual(cyber_source["section"], "Security principles")
        self.assertEqual(
            cyber_source["metadata"]["heading_path"],
            ["Security principles"],
        )
        self.assertEqual(len(result.sources), 1)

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

    def test_more_chunks_from_one_document_do_not_inflate_confidence(self) -> None:
        first = RetrievalResult(
            original_query="What is the CIA triad?",
            source_document="cybersecurity.txt",
            chunk_id="cyber-1",
            retrieved_text="The CIA triad consists of confidentiality and integrity.",
            cosine_distance=0.1,
            relevance_score=0.9,
        )
        second = RetrievalResult(
            original_query="What is the CIA triad?",
            source_document="cybersecurity.txt",
            chunk_id="cyber-2",
            retrieved_text="Availability is another principle of the CIA triad.",
            cosine_distance=0.1,
            relevance_score=0.9,
        )
        one_chunk = generate_response(
            "What is the CIA triad?",
            "factual",
            [first],
        )
        multiple_chunks = generate_response(
            "What is the CIA triad?",
            "factual",
            [first, second],
        )

        self.assertEqual(
            multiple_chunks.confidence_score,
            one_chunk.confidence_score,
        )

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
