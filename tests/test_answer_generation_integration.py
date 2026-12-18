"""End-to-end response checks against the project's existing indexed content."""

import os
import sqlite3
import unittest
from unittest.mock import patch

from src.conversation_memory_agent import conversation_memory_agent
from src.orchestrator import orchestrate_query
from src.vector_store import DB_PATH


MACHINE_LEARNING_SOURCE = "Machine_Learning_Test.txt"
CYBERSECURITY_SOURCE = "Cybersecurity Fundamentals and Information Security.docx"


class IndexedAnswerPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DB_PATH.is_file():
            raise unittest.SkipTest("The existing indexed knowledge database is unavailable.")
        connection = sqlite3.connect(
            f"file:{DB_PATH.as_posix()}?mode=ro",
            uri=True,
        )
        try:
            sources = {
                row[0]
                for row in connection.execute(
                    "SELECT DISTINCT source FROM knowledge_chunks"
                )
            }
        finally:
            connection.close()
        if not {MACHINE_LEARNING_SOURCE, CYBERSECURITY_SOURCE}.issubset(sources):
            raise unittest.SkipTest(
                "The pre-indexed machine-learning and cybersecurity sources are unavailable."
            )

    def setUp(self) -> None:
        self.no_provider = patch.dict(os.environ, {"NEXUS_LLM_API_KEY": ""})
        self.no_provider.start()
        self.addCleanup(self.no_provider.stop)

    def test_machine_learning_definition_uses_direct_evidence_and_confidence(self) -> None:
        response = orchestrate_query("What is machine learning?")
        answer = response.generated_answer or ""

        self.assertEqual(response.resolved_query, "What is machine learning?")
        self.assertEqual(response.retrieval_response.original_query, "What is machine learning?")
        self.assertTrue(answer.startswith("Machine Learning (ML) is a branch"))
        self.assertNotIn("Natural Language Processing", answer)
        self.assertNotIn("MACHINE LEARNING FUNDAMENTALS", answer)
        self.assertEqual(
            [result.source_document for result in response.retrieval_results],
            [MACHINE_LEARNING_SOURCE],
        )
        self.assertEqual(
            [source.chunk_id for source in response.sources],
            [response.retrieval_results[0].chunk_id],
        )
        self.assertAlmostEqual(
            response.answer_confidence,
            response.sources[0].relevance_score,
            places=3,
        )

    def test_machine_learning_follow_up_resolves_and_explains_all_three_types(self) -> None:
        first_query = "What is machine learning?"
        first_response = orchestrate_query(first_query)
        memory = [conversation_memory_agent.build_entry(first_query, first_response)]
        follow_up = "What are its types?"
        context = conversation_memory_agent.select_context(follow_up, memory)
        response = orchestrate_query(follow_up, conversation_context=context.text)
        answer = response.generated_answer or ""

        self.assertEqual(response.original_query, follow_up)
        self.assertEqual(response.resolved_query, "What are the types of machine learning?")
        self.assertEqual(
            response.retrieval_response.original_query,
            "What are the types of machine learning?",
        )
        for evidence in (
            "three major categories",
            "Supervised learning uses labelled datasets",
            "Each training example contains input information",
            "Unsupervised learning works with datasets",
            "identify hidden patterns",
            "Reinforcement Learning is a machine learning approach",
            "rewards or penalties",
        ):
            self.assertIn(evidence.casefold(), answer.casefold())
        self.assertNotIn("Natural Language Processing", answer)
        self.assertNotIn("Artificial Intelligence and Retrieval", answer)
        self.assertEqual(
            [result.chunk_index for result in response.retrieval_results],
            [0, 1, 2],
        )
        self.assertEqual(
            {source.source_document for source in response.sources},
            {MACHINE_LEARNING_SOURCE},
        )
        self.assertEqual(
            response.answer_confidence,
            round(
                sum(source.relevance_score for source in response.sources)
                / len(response.sources),
                3,
            ),
        )

    def test_supervised_learning_answer_stays_with_the_requested_category(self) -> None:
        response = orchestrate_query("Explain supervised learning.")
        answer = response.generated_answer or ""

        self.assertIn("Supervised learning uses labelled datasets", answer)
        self.assertIn("Each training example contains input information", answer)
        self.assertNotIn("Unsupervised learning", answer)
        self.assertNotIn("Reinforcement Learning", answer)
        self.assertEqual(
            {source.chunk_index for source in response.sources},
            {1},
        )

    def test_cybersecurity_definition_uses_its_direct_source(self) -> None:
        response = orchestrate_query("What is cybersecurity?")
        answer = response.generated_answer or ""

        self.assertTrue(answer.startswith("Cybersecurity is the practice"))
        self.assertNotIn("machine learning", answer.casefold())
        self.assertEqual(
            {source.source_document for source in response.sources},
            {CYBERSECURITY_SOURCE},
        )
        self.assertEqual(
            {source.chunk_index for source in response.sources},
            {0},
        )

    def test_cia_triad_answer_covers_each_supported_principle(self) -> None:
        response = orchestrate_query("Explain the CIA Triad.")
        answer = response.generated_answer or ""

        self.assertTrue(answer.startswith("The CIA Triad is a fundamental model"))
        for term in (
            "Confidentiality",
            "Integrity",
            "Availability",
            "accessible only to authorised individuals",
            "remains accurate",
            "remain accessible",
        ):
            self.assertIn(term.casefold(), answer.casefold())
        self.assertEqual(
            {source.source_document for source in response.sources},
            {CYBERSECURITY_SOURCE},
        )


if __name__ == "__main__":
    unittest.main()
