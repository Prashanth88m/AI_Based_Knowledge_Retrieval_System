"""UI regression tests for the NEXUS Streamlit app."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.orchestrator import orchestrate_query
from src.retrieval_agent import retrieve


CYBERSECURITY_CANDIDATE = {
    "chunk_id": "cyber-1",
    "source": "cybersecurity.txt",
    "chunk_index": 2,
    "text": "The CIA triad consists of confidentiality, integrity, and availability.",
    "distance": 0.1,
}


class AppNavigationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app_path = Path(__file__).resolve().parents[1] / "app.py"

    def test_chat_is_initial_view_and_all_pages_render(self) -> None:
        app = AppTest.from_file(str(self.app_path)).run(timeout=30)

        self.assertEqual(app.session_state["active_view"], "Chat")
        self.assertTrue(
            any(
                "Ask anything about your knowledge base" in item.value
                for item in app.header
            )
        )
        self.assertIn(
            "YOUR KNOWLEDGE WORKSPACE",
            [item.value for item in app.caption],
        )
        self.assertEqual(
            [
                app.get_by_key(f"chat_suggestion_{index}").label
                for index in range(3)
            ],
            [
                "Explain the CIA triad",
                "How does document indexing work?",
                "Compare supervised and unsupervised learning",
            ],
        )
        for key in (
            "navigate_knowledge_library",
            "navigate_intelligence",
            "navigate_settings",
        ):
            app.get_by_key(key).click().run(timeout=30)
            self.assertFalse(app.exception, f"Streamlit exception in {key}")

        app.get_by_key("new_chat").click().run(timeout=30)
        self.assertEqual(app.session_state["active_view"], "Chat")
        self.assertFalse(app.exception)

    def test_sidebar_collapse_keeps_icon_navigation_available(self) -> None:
        app = AppTest.from_file(str(self.app_path)).run(timeout=30)

        app.get_by_key("sidebar_toggle").click().run(timeout=30)
        self.assertTrue(app.session_state["sidebar_collapsed"])
        for key, destination in (
            ("navigate_knowledge_library", "Knowledge Library"),
            ("navigate_intelligence", "Intelligence"),
            ("navigate_settings", "Settings"),
        ):
            app.get_by_key(key).click().run(timeout=30)
            self.assertTrue(app.session_state["sidebar_collapsed"])
            self.assertEqual(app.session_state["active_view"], destination)
            self.assertFalse(app.exception, f"Streamlit exception in {key}")

        app.get_by_key("sidebar_toggle").click().run(timeout=30)
        self.assertFalse(app.session_state["sidebar_collapsed"])
        self.assertEqual(app.session_state["active_view"], "Settings")
        self.assertFalse(app.exception)

    def test_retrieval_settings_persist_across_navigation(self) -> None:
        app = AppTest.from_file(str(self.app_path)).run(timeout=30)

        app.get_by_key("navigate_settings").click().run(timeout=30)
        app.slider[0].set_value(4).run(timeout=30)
        app.get_by_key("new_chat").click().run(timeout=30)
        app.get_by_key("navigate_settings").click().run(timeout=30)

        self.assertEqual(app.slider[0].value, 4)
        self.assertFalse(app.exception)

    def test_settings_keeps_clear_action_confirmation_gated(self) -> None:
        app = AppTest.from_file(str(self.app_path)).run(timeout=30)

        app.get_by_key("navigate_settings").click().run(timeout=30)

        self.assertTrue(app.get_by_key("clear_knowledge_base").disabled)
        self.assertIn("confirm_clear_knowledge_base", app.session_state)
        self.assertFalse(app.exception)

    def test_library_upload_can_be_indexed_without_mutating_the_database(self) -> None:
        app = AppTest.from_file(str(self.app_path)).run(timeout=30)
        app.get_by_key("navigate_knowledge_library").click().run(timeout=30)

        self.assertTrue(app.get_by_key("index_documents").disabled)
        app.file_uploader(key="document_uploader").set_value(
            ("sample.txt", b"Knowledge indexing test content.", "text/plain")
        ).run(timeout=30)
        self.assertFalse(app.get_by_key("index_documents").disabled)

        with patch("src.vector_store.add_chunks") as add_chunks:
            app.get_by_key("index_documents").click().run(timeout=30)

        add_chunks.assert_called_once()
        self.assertEqual(add_chunks.call_args.args[1], "sample.txt")
        self.assertFalse(app.exception)

    def test_chat_submission_displays_grounded_answer_and_citation(self) -> None:
        def fake_retrieval(query, top_k, min_relevance_score):
            return retrieve(
                query,
                top_k=top_k,
                min_relevance_score=min_relevance_score,
                search_function=lambda _query, _limit: [CYBERSECURITY_CANDIDATE],
            )

        with patch.dict(os.environ, {"NEXUS_LLM_API_KEY": ""}):
            response = orchestrate_query(
                "What is the CIA triad in cybersecurity?",
                retrieval_function=fake_retrieval,
            )

        app = AppTest.from_file(str(self.app_path)).run(timeout=30)
        with patch("src.orchestrator.orchestrate_query", return_value=response) as run_query:
            app.chat_input[0].set_value(
                "What is the CIA triad in cybersecurity?"
            ).run(timeout=30)

        displayed_text = "\n".join(
            element.value for element in (*app.markdown, *app.caption)
        )
        self.assertEqual(run_query.call_count, 1)
        self.assertIn("confidentiality", displayed_text.lower())
        self.assertIn("Evidence strength, not a guarantee", displayed_text)
        self.assertTrue(
            any("cybersecurity.txt" in item.label for item in app.expander)
        )
        self.assertTrue(any("Chunk ID: cyber-1" in item.value for item in app.caption))
        saved_response = app.session_state["conversations"][0]["turns"][0]["response"]
        self.assertIn(
            "CIA triad consists",
            saved_response.response_generation.sources[0].retrieved_text,
        )
        self.assertEqual(len(app.session_state["conversations"]), 1)
        self.assertFalse(app.exception)

    def test_new_chat_preserves_history_and_can_reopen_a_conversation(self) -> None:
        app = AppTest.from_file(str(self.app_path)).run(timeout=30)
        app.session_state["conversations"] = [
            {
                "id": 1,
                "title": "CIA triad",
                "turns": [
                    {
                        "query": "Explain the CIA triad.",
                        "response": None,
                        "error": None,
                    }
                ],
            }
        ]
        app.session_state["next_conversation_id"] = 2
        app.session_state["active_conversation_id"] = 1
        app.run(timeout=30)

        app.get_by_key("new_chat").click().run(timeout=30)
        self.assertEqual(len(app.session_state["conversations"]), 2)

        app.get_by_key("open_chat_1").click().run(timeout=30)
        self.assertEqual(app.session_state["active_conversation_id"], 1)
        self.assertEqual(app.session_state["active_view"], "Chat")
        self.assertTrue(any("Explain the CIA triad." in item.value for item in app.markdown))
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
