"""Unit tests for deterministic M2.1 query classification."""

import unittest

from src.query_understanding import (
    ROUTE_CLARIFICATION,
    ROUTE_RETRIEVAL,
    understand_query,
)


class QueryUnderstandingTests(unittest.TestCase):
    def test_factual_cybersecurity_query(self) -> None:
        result = understand_query("What is the CIA triad in cybersecurity?")
        self.assertEqual(result.query_type, "factual")
        self.assertEqual(result.routing_decision, ROUTE_RETRIEVAL)
        self.assertGreaterEqual(result.classification_confidence, 0.9)
        self.assertFalse(result.requires_clarification)

    def test_factual_machine_learning_query(self) -> None:
        result = understand_query("What is overfitting in machine learning?")
        self.assertEqual(result.query_type, "factual")
        self.assertEqual(result.routing_decision, ROUTE_RETRIEVAL)

    def test_procedural_cybersecurity_query(self) -> None:
        result = understand_query("How do I configure multi-factor authentication?")
        self.assertEqual(result.query_type, "procedural")
        self.assertEqual(result.routing_decision, ROUTE_RETRIEVAL)

    def test_procedural_machine_learning_query(self) -> None:
        result = understand_query("What steps are involved in training a machine learning model?")
        self.assertEqual(result.query_type, "procedural")
        self.assertEqual(result.routing_decision, ROUTE_RETRIEVAL)

    def test_comparative_cybersecurity_query(self) -> None:
        result = understand_query("What is the difference between symmetric and asymmetric encryption?")
        self.assertEqual(result.query_type, "comparative")
        self.assertEqual(result.routing_decision, ROUTE_RETRIEVAL)
        self.assertIn("difference between", " ".join(result.explanation).lower())

    def test_comparative_machine_learning_query(self) -> None:
        result = understand_query("How does supervised learning differ from unsupervised learning?")
        self.assertEqual(result.query_type, "comparative")
        self.assertEqual(result.routing_decision, ROUTE_RETRIEVAL)

    def test_ambiguous_reference_query(self) -> None:
        result = understand_query("Explain this")
        self.assertEqual(result.query_type, "ambiguous")
        self.assertEqual(result.routing_decision, ROUTE_CLARIFICATION)
        self.assertTrue(result.requires_clarification)

    def test_empty_query_is_ambiguous(self) -> None:
        result = understand_query("   ")
        self.assertEqual(result.query_type, "ambiguous")
        self.assertEqual(result.routing_decision, ROUTE_CLARIFICATION)
        self.assertEqual(result.classification_confidence, 1.0)

    def test_result_is_serialisable(self) -> None:
        result = understand_query("What is phishing?").to_dict()
        self.assertEqual(result["original_query"], "What is phishing?")
        self.assertIsInstance(result["explanation"], list)


if __name__ == "__main__":
    unittest.main()
