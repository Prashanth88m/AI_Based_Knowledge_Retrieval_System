"""Tests for general-purpose NEXUS evaluation helpers and corpus fixtures."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

from evaluation.build_corpus import CORPUS_DIR, build_corpus
from evaluation.runner import (
    _evaluate_question,
    _answer_quality,
    _generate_programmatic_questions,
    _matching_quotes,
    render_markdown_report,
)
from src.document_loader import extract_text
from src.orchestrator import orchestrate_query
from src.retrieval_agent import retrieve


ROOT = Path(__file__).resolve().parents[1]


class EvaluationFrameworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build_corpus()
        cls.dataset = json.loads(
            (ROOT / "evaluation" / "questions.json").read_text(encoding="utf-8")
        )

    def test_corpus_contains_all_supported_document_formats(self) -> None:
        self.assertEqual(
            {path.suffix.lower() for path in CORPUS_DIR.iterdir() if path.is_file()},
            {".pdf", ".docx", ".txt", ".csv"},
        )

    def test_extraction_checks_are_defined_for_each_fixture(self) -> None:
        self.assertEqual(
            set(self.dataset["ingestion_checks"]),
            {path.name for path in CORPUS_DIR.iterdir() if path.is_file()},
        )
        for filename, checks in self.dataset["ingestion_checks"].items():
            extracted = extract_text(filename, (CORPUS_DIR / filename).read_bytes())
            self.assertTrue(extracted.strip(), filename)
            self.assertTrue(checks["headings"], filename)
            self.assertTrue(checks["text_spans"], filename)

    def test_reference_questions_cover_general_information_needs(self) -> None:
        intents = {question["intent"] for question in self.dataset["questions"]}
        self.assertTrue(
            {
                "definition", "explanation", "applications", "classification",
                "comparison", "example", "process", "summary", "multi_part",
                "cross_section", "cross_document", "contextual_follow_up",
                "insufficient_evidence",
            }.issubset(intents)
        )

    def test_programmatic_questions_derive_targets_from_sections_and_csv(self) -> None:
        generated = _generate_programmatic_questions(self.dataset)

        self.assertGreaterEqual(len(generated), 20)
        self.assertTrue(all(item["origin"] == "programmatic" for item in generated))
        self.assertTrue(
            any(item["intent"] == "generated_section_summary" for item in generated)
        )
        self.assertTrue(
            any(item["intent"] == "generated_csv_lookup" for item in generated)
        )
        for item in generated:
            self.assertEqual(len(item["evidence"]), 1)
            self.assertIn("quote", item["evidence"][0])

    def test_retrieval_reference_matching_uses_expected_source_spans(self) -> None:
        expected = [
            {"document": "guide.pdf", "quote": "shade pavement and building walls"}
        ]
        passages = [
            {
                "document": "guide.pdf",
                "text": "Mature trees shade pavement and building walls.",
            },
            {"document": "other.pdf", "text": "Unrelated content."},
        ]
        self.assertEqual(_matching_quotes(passages, expected), expected)

    def test_evaluation_trace_maps_reference_evidence_to_selected_sentence(self) -> None:
        question = {
            "id": "cybersecurity-definition",
            "origin": "manually_annotated",
            "intent": "definition",
            "query": "What is cybersecurity?",
            "answerable": True,
            "evidence": [
                {
                    "document": "cybersecurity.txt",
                    "quote": (
                        "Cybersecurity is the practice of protecting systems and data "
                        "from digital attacks."
                    ),
                }
            ],
            "claims": [],
        }
        candidate = {
            "chunk_id": "cyber-definition",
            "source": "cybersecurity.txt",
            "chunk_index": 0,
            "text": question["evidence"][0]["quote"],
            "distance": 0.1,
        }

        def retrieve_for_evaluation(
            query: str,
            top_k: int,
            min_relevance_score: float,
            include_diagnostics: bool = False,
        ):
            return retrieve(
                query,
                top_k=top_k,
                min_relevance_score=min_relevance_score,
                include_diagnostics=include_diagnostics,
                search_function=lambda _query, _limit: [candidate],
            )

        response = orchestrate_query(
            question["query"],
            retrieval_function=retrieve_for_evaluation,
            include_diagnostics=True,
        )

        with patch("evaluation.runner.orchestrate_query", return_value=response):
            result = _evaluate_question(
                question,
                {"top_k": 3, "min_relevance_score": 0.3},
            )

        trace = result["diagnostics"]
        evidence_trace = trace["evaluation_evidence_usage"]["reference_evidence"][0]
        self.assertEqual(trace["query_processing"]["original_query"], question["query"])
        self.assertEqual(trace["retrieval"]["candidates"][0]["chunk_id"], "cyber-definition")
        self.assertEqual(evidence_trace["retrieved_candidate_chunk_ids"], ["cyber-definition"])
        self.assertEqual(evidence_trace["selected_sentence_chunk_ids"], ["cyber-definition"])
        self.assertEqual(evidence_trace["disposition"], "selected_sentence_matches_reference")

    def test_answer_quality_reports_claim_coverage_repetition_and_support(self) -> None:
        question = {
            "query": "What benefits are described?",
            "evidence": [{"quote": "Trees provide shade and habitat."}],
            "claims": ["provide shade", "habitat"],
        }
        cited = [{"text": "Trees provide shade and habitat."}]
        answer = (
            "Trees provide shade and habitat. "
            "Trees provide shade and habitat."
        )
        metrics = _answer_quality(answer, cited, question)

        self.assertEqual(metrics["reference_claims"]["score"], 1.0)
        self.assertEqual(metrics["unsupported_claim_rate_proxy"], 0.0)
        self.assertEqual(len(metrics["repeated_sentence_pairs"]), 1)

    def test_report_contains_aggregate_and_individual_failures(self) -> None:
        report = render_markdown_report(
            {
                "generated_at_utc": "2026-01-01T00:00:00+00:00",
                "embedding_model": "local-model",
                "runtime": {
                    "python": "3.11",
                    "sqlite": "3.45",
                    "packages": {},
                },
                "summary": {
                    "evaluation_mode": "extractive",
                    "retrieval_settings": {},
                    "question_count": 1,
                    "manual_question_count": 1,
                    "programmatic_question_count": 0,
                    "recall_at_k": 0.5,
                    "mean_reciprocal_rank": 0.5,
                    "relevant_evidence_coverage": 0.5,
                    "answer_correctness_proxy": 0.5,
                    "reference_claim_completeness": 0.5,
                    "answer_relevance_proxy": 0.5,
                    "repetition_rate_proxy": 0.0,
                    "unsupported_claim_rate_proxy": 0.5,
                    "citation_precision": 0.5,
                    "citation_recall": 0.5,
                    "sentence_evidence_support_proxy": 0.5,
                    "abstention_accuracy": 1.0,
                    "follow_up_resolution_accuracy": 0.0,
                    "follow_up_context_retention": 1.0,
                },
                "ingestion": {
                    "aggregate": {
                        "headings": {"expected": 1, "matched": 1, "score": 1.0}
                    }
                },
                "questions": [
                    {
                        "id": "missing-evidence",
                        "origin": "manually_annotated",
                        "intent": "definition",
                        "query": "What is absent?",
                        "retrieval_recall": 0.0,
                        "evidence_coverage": 0.0,
                        "reciprocal_rank": 0.0,
                        "answer_quality": {
                            "reference_claims": {
                                "score": 0.0,
                                "missing": ["required fact"],
                            }
                        },
                        "citations": {"precision": 0.0, "recall": 0.0},
                        "answer_status": "insufficient_evidence",
                        "failures": ["retrieval evidence incomplete"],
                        "relevant_evidence": {
                            "missing_quotes": ["required passage"]
                        },
                        "answer": "No evidence.",
                    }
                ],
            }
        )
        self.assertIn("Aggregate scores", report)
        self.assertIn("missing-evidence", report)
        self.assertIn("retrieval evidence incomplete", report)


if __name__ == "__main__":
    unittest.main()
