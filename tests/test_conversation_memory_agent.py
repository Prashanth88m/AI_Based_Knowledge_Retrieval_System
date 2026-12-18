"""Focused tests for bounded M3.2 conversational memory."""

import unittest

from src.conversation_memory_agent import (
    MAX_CONTEXT_CHARS,
    MAX_RELEVANT_TURNS,
    ConversationMemoryAgent,
)


class ConversationMemoryAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = ConversationMemoryAgent()
        self.memory = [
            {
                "query": "Explain the CIA triad in cybersecurity.",
                "clarification_responses": [],
                "answer": (
                    "The CIA triad describes confidentiality, integrity, and "
                    "availability in information security."
                ),
                "referenced_documents": ["security-guide.pdf"],
                "sources": [
                    {
                        "document": "security-guide.pdf",
                        "chunk_id": "chunk-7",
                        "evidence_id": "E01",
                    }
                ],
            },
            {
                "query": "What is overfitting in machine learning?",
                "clarification_responses": [],
                "answer": "Overfitting occurs when a model fits training noise.",
                "referenced_documents": ["ml-notes.docx"],
                "sources": [],
            },
        ]

    def test_follow_up_selects_relevant_prior_topic_and_citation(self) -> None:
        context = self.agent.select_context("What about its availability?", self.memory)

        self.assertTrue(context.is_available)
        self.assertIn("CIA triad", context.text)
        self.assertIn("security-guide.pdf", context.text)
        self.assertEqual(context.referenced_documents, ("security-guide.pdf",))
        self.assertEqual(context.relevant_turn_indexes, (0,))

    def test_follow_up_is_resolved_without_appending_answer_context(self) -> None:
        context = self.agent.select_context("What are its types?", self.memory + [{
            "query": "What is machine learning?",
            "resolved_query": "What is machine learning?",
            "answer": "Machine learning identifies patterns in data.",
            "referenced_documents": ["ml-notes.docx"],
            "sources": [],
        }])

        self.assertEqual(
            self.agent.resolve_query("What are its types?", context.text),
            "What are the types of machine learning?",
        )

    def test_follow_up_prefers_the_resolved_prior_question(self) -> None:
        entry = {
            "query": "What are its types?",
            "resolved_query": "What are the types of machine learning?",
            "answer": "Supervised, unsupervised, and reinforcement learning.",
            "referenced_documents": ["ml-notes.docx"],
            "sources": [],
        }
        context = self.agent.select_context("What is its purpose?", [entry])

        self.assertEqual(
            self.agent.resolve_query("What is its purpose?", context.text),
            "What is the purpose of machine learning?",
        )

    def test_explicit_new_topic_does_not_inherit_stale_context(self) -> None:
        context = self.agent.select_context(
            "How does gradient descent optimize a machine learning model?",
            self.memory,
        )

        self.assertIn("overfitting", context.text.lower())
        self.assertNotIn("CIA triad", context.text)

    def test_topic_switch_to_unrelated_domain_returns_no_context(self) -> None:
        context = self.agent.select_context(
            "How do symmetric encryption keys work?",
            self.memory,
        )

        self.assertFalse(context.is_available)

    def test_context_is_bounded_to_recent_relevant_turns(self) -> None:
        many_turns = [
            {
                **self.memory[0],
                "query": f"Explain cybersecurity encryption {index}.",
                "answer": "Evidence. " * 200,
            }
            for index in range(MAX_RELEVANT_TURNS + 4)
        ]

        context = self.agent.select_context(
            "How does encryption work?",
            many_turns,
        )

        self.assertLessEqual(len(context.text), MAX_CONTEXT_CHARS)
        self.assertLessEqual(len(context.relevant_turn_indexes), MAX_RELEVANT_TURNS)

    def test_memory_entry_retains_clarification_and_answer_sources(self) -> None:
        entry = self.agent.build_entry(
            "Explain this",
            None,
            clarification_responses=("Cybersecurity",),
        )

        self.assertEqual(entry["clarification_responses"], ["Cybersecurity"])
        self.assertEqual(entry["answer"], "")
        self.assertEqual(entry["referenced_documents"], [])
        self.assertEqual(entry["resolved_query"], "Explain this")


if __name__ == "__main__":
    unittest.main()
