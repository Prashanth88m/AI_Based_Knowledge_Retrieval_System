"""Focused tests for the M3.1 clarification agent."""

import unittest

from src.clarification_agent import ClarificationAgent


class ClarificationAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = ClarificationAgent()

    def test_generic_and_empty_queries_get_targeted_questions(self) -> None:
        empty = self.agent.assess("  ")
        generic = self.agent.assess("Explain this")

        self.assertTrue(empty.requires_clarification)
        self.assertIn("topic", empty.follow_up_question.lower())
        self.assertTrue(generic.requires_clarification)
        self.assertIn("concept", generic.follow_up_question.lower())

    def test_property_without_a_subject_requests_the_missing_topic(self) -> None:
        result = self.agent.assess("What are the advantages?")

        self.assertTrue(result.requires_clarification)
        self.assertEqual(result.follow_up_question, "Which topic should I focus on?")

    def test_context_resolves_a_short_follow_up(self) -> None:
        result = self.agent.assess(
            "How does it work?",
            "Earlier question: How does symmetric encryption work?",
        )

        self.assertFalse(result.requires_clarification)

    def test_three_independent_requests_pause_for_scope(self) -> None:
        result = self.agent.assess(
            "Explain the CIA triad, define overfitting, and describe encryption."
        )

        self.assertTrue(result.requires_clarification)
        self.assertEqual(len(result.information_requests), 3)
        self.assertIn("Which one", result.follow_up_question)

    def test_two_related_requests_can_continue_together(self) -> None:
        result = self.agent.assess(
            "What is encryption and how does it protect data?"
        )

        self.assertFalse(result.requires_clarification)
        self.assertEqual(len(result.information_requests), 2)

    def test_clarification_refines_an_unresolved_reference(self) -> None:
        self.assertEqual(
            self.agent.refine_query("Explain this", "cybersecurity"),
            "Explain cybersecurity",
        )

    def test_clarification_response_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            self.agent.refine_query("Explain this", " ")
        with self.assertRaises(ValueError):
            self.agent.refine_query("Explain this", "x" * 501)

    def test_multi_part_clarification_can_select_one_request_or_confirm_all(self) -> None:
        query = (
            "Explain the CIA triad, define overfitting, and describe encryption."
        )

        self.assertEqual(
            self.agent.refine_query(query, "overfitting"),
            "define overfitting",
        )
        all_parts = self.agent.refine_query(query, "all of them")
        self.assertFalse(self.agent.assess(all_parts).requires_clarification)


if __name__ == "__main__":
    unittest.main()
