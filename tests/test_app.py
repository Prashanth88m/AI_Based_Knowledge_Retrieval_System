"""UI regression tests for the NEXUS Streamlit app."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.orchestrator import orchestrate_query
from src.retrieval_agent import retrieve
from src.voice_interaction import append_transcript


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

    def _run_with_composer(
        self,
        app: AppTest,
        *,
        value: str = "",
        submitted: str | None = None,
        open_voice: bool = False,
    ) -> None:
        app.session_state["chat_draft"] = value
        result = SimpleNamespace(
            value=value,
            submitted=submitted,
            open_voice=open_voice,
        )
        idle = SimpleNamespace(value="", submitted=None, open_voice=False)
        with patch(
            "src.voice_interaction.chat_composer",
            side_effect=[result, idle, idle],
        ):
            app.run(timeout=30)

    def test_chat_is_initial_view_and_all_pages_render(self) -> None:
        app = AppTest.from_file(str(self.app_path)).run(timeout=30)

        self.assertEqual(app.session_state["active_view"], "Chat")
        self.assertEqual(len(app.chat_input), 0)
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
        self.assertIn("voice_language", app.session_state)
        self.assertFalse(app.exception)

    def test_clarification_response_is_combined_before_retrieval(self) -> None:
        app = AppTest.from_file(str(self.app_path)).run(timeout=30)
        self._run_with_composer(
            app,
            value="Explain this",
            submitted="Explain this",
        )

        conversation = app.session_state["conversations"][0]
        self.assertIsNotNone(conversation["pending_clarification"])
        self.assertTrue(conversation["turns"][0]["clarification_questions"])

        response = orchestrate_query(
            "Explain cybersecurity",
            retrieval_function=lambda query, top_k, min_relevance_score: retrieve(
                query,
                top_k=top_k,
                min_relevance_score=min_relevance_score,
                search_function=lambda _query, _limit: [CYBERSECURITY_CANDIDATE],
            ),
        )
        with patch(
            "src.orchestrator.orchestrate_query",
            return_value=response,
        ) as run_query:
            self._run_with_composer(
                app,
                value="cybersecurity",
                submitted="cybersecurity",
            )

        self.assertEqual(run_query.call_count, 1)
        self.assertEqual(run_query.call_args.args[0], "Explain cybersecurity")
        completed = app.session_state["conversations"][0]
        self.assertIsNone(completed["pending_clarification"])
        self.assertEqual(
            completed["turns"][0]["clarification_responses"],
            ["cybersecurity"],
        )
        self.assertEqual(len(completed["memory"]), 1)
        self.assertFalse(app.exception)

    def test_microphone_opens_dialog_and_cancel_discards_recording(self) -> None:
        app = AppTest.from_file(str(self.app_path)).run(timeout=30)
        app.session_state["chat_draft"] = "Keep this draft"
        self._run_with_composer(
            app,
            value="Keep this draft",
            open_voice=True,
        )

        self.assertTrue(app.session_state["voice_dialog_open"])
        self.assertTrue(app.get_by_key("cancel_voice_input"))

        with patch("src.orchestrator.orchestrate_query") as run_query:
            app.get_by_key("cancel_voice_input").click().run(timeout=30)

        run_query.assert_not_called()
        self.assertFalse(app.session_state["voice_dialog_open"])
        self.assertEqual(app.session_state["chat_draft"], "Keep this draft")
        self.assertEqual(app.session_state["conversations"], [])
        self.assertFalse(app.exception)

    def test_voice_transcript_appends_to_existing_draft(self) -> None:
        self.assertEqual(
            append_transcript(" Explain ", " the CIA triad "),
            "Explain the CIA triad",
        )
        self.assertEqual(append_transcript("", "  Explain "), "Explain")

    def test_voice_transcript_is_inserted_for_editing_before_submission(self) -> None:
        app = AppTest.from_file(str(self.app_path)).run(timeout=30)
        app.session_state["chat_draft"] = "Explain"
        app.session_state["pending_voice_transcript"] = " the CIA triad "
        with patch(
            "src.voice_interaction.chat_composer",
            return_value=SimpleNamespace(
                value=None,
                submitted=None,
                open_voice=False,
            ),
        ) as composer:
            app.run(timeout=30)

        self.assertFalse(app.session_state["voice_dialog_open"])
        self.assertEqual(app.session_state["chat_draft"], "Explain the CIA triad")
        self.assertEqual(
            composer.call_args.kwargs["value"],
            "Explain the CIA triad",
        )
        self.assertFalse(app.exception)

        edited_query = "Explain the CIA triad in cybersecurity"
        with patch("src.orchestrator.orchestrate_query") as run_query:
            self._run_with_composer(
                app,
                value=edited_query,
            )
        run_query.assert_not_called()
        self.assertEqual(app.session_state["chat_draft"], edited_query)

        with patch.dict(os.environ, {"NEXUS_LLM_API_KEY": ""}):
            response = orchestrate_query(
                edited_query,
                retrieval_function=lambda query, top_k, min_relevance_score: retrieve(
                    query,
                    top_k=top_k,
                    min_relevance_score=min_relevance_score,
                    search_function=lambda _query, _limit: [
                        CYBERSECURITY_CANDIDATE
                    ],
                ),
            )
        with patch(
            "src.orchestrator.orchestrate_query",
            return_value=response,
        ) as run_query:
            self._run_with_composer(
                app,
                value=edited_query,
                submitted=edited_query,
            )

        self.assertEqual(run_query.call_count, 1)
        self.assertEqual(run_query.call_args.args[0], edited_query)
        self.assertFalse(app.session_state["voice_dialog_open"])
        self.assertEqual(
            app.session_state["conversations"][0]["turns"][0]["query"],
            edited_query,
        )
        self.assertFalse(app.exception)

    def test_stale_composer_state_does_not_replace_the_current_draft(self) -> None:
        app = AppTest.from_file(str(self.app_path)).run(timeout=30)
        app.session_state["chat_draft"] = "A manually typed draft"
        stale_component_result = SimpleNamespace(
            value="",
            submitted=None,
            open_voice=False,
            mobile_compact=False,
        )

        with patch(
            "src.voice_interaction.chat_composer",
            return_value=stale_component_result,
        ):
            app.get_by_key("sidebar_toggle").click().run(timeout=30)

        self.assertEqual(
            app.session_state["chat_draft"],
            "A manually typed draft",
        )
        self.assertFalse(app.exception)

    def test_chat_composer_submits_to_existing_answer_pipeline(self) -> None:
        query = "What is the CIA triad in cybersecurity?"
        with patch.dict(os.environ, {"NEXUS_LLM_API_KEY": ""}):
            response = orchestrate_query(
                query,
                retrieval_function=lambda search_query, top_k, min_relevance_score: retrieve(
                    search_query,
                    top_k=top_k,
                    min_relevance_score=min_relevance_score,
                    search_function=lambda _query, _limit: [
                        CYBERSECURITY_CANDIDATE
                    ],
                ),
            )
        app = AppTest.from_file(str(self.app_path)).run(timeout=30)

        with patch(
            "src.orchestrator.orchestrate_query",
            return_value=response,
        ) as run_query:
            self._run_with_composer(
                app,
                value=query,
                submitted=query,
            )

        self.assertEqual(run_query.call_count, 1)
        self.assertEqual(run_query.call_args.args[0], query)
        self.assertTrue(
            any("confidentiality" in item.value.lower() for item in app.markdown)
        )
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
        with patch(
            "src.orchestrator.orchestrate_query",
            return_value=response,
        ) as run_query:
            self._run_with_composer(
                app,
                value="What is the CIA triad in cybersecurity?",
                submitted="What is the CIA triad in cybersecurity?",
            )

        displayed_text = "\n".join(
            element.value for element in (*app.markdown, *app.caption)
        )
        self.assertEqual(run_query.call_count, 1)
        self.assertIn("confidentiality", displayed_text.lower())
        self.assertIn("Evidence strength, not a guarantee", displayed_text)
        self.assertTrue(
            any("cybersecurity.txt" in item.label for item in app.expander)
        )
        self.assertTrue(
            any("[E01]" in item.value for item in app.caption)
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

    def test_new_chat_clears_voice_and_query_state_without_clearing_knowledge(self) -> None:
        app = AppTest.from_file(str(self.app_path)).run(timeout=30)
        previous_conversation = {
            "id": 1,
            "title": "Previous chat",
            "turns": [],
            "memory": [{"query": "Previous query"}],
            "pending_clarification": {"query": "Explain this"},
        }
        app.session_state["conversations"] = [previous_conversation]
        app.session_state["next_conversation_id"] = 2
        app.session_state["active_conversation_id"] = 1
        app.session_state["chat_draft"] = "previous voice query"
        app.session_state["pending_voice_transcript"] = "unfinished transcript"
        app.session_state["voice_dialog_open"] = True
        app.session_state["voice_reset_token"] = 3
        app.session_state["pending_chat_prompt"] = "previous prompt"
        app.session_state["last_query"] = "previous query"
        app.session_state["last_retrieval_response"] = "previous retrieval"
        app.session_state["last_orchestration_response"] = "previous response"
        app.session_state["last_activity"] = "previous activity"

        with patch("src.vector_store.clear_knowledge_base") as clear_knowledge_base, patch(
            "src.vector_store.add_chunks"
        ) as add_chunks:
            app.get_by_key("new_chat").click().run(timeout=30)

        self.assertEqual(app.session_state["active_conversation_id"], 2)
        self.assertEqual(app.session_state["chat_draft"], "")
        self.assertIsNone(app.session_state.get("pending_voice_transcript"))
        self.assertFalse(app.session_state["voice_dialog_open"])
        self.assertEqual(app.session_state["voice_reset_token"], 4)
        self.assertIsNone(app.session_state["pending_chat_prompt"])
        self.assertIsNone(app.session_state["last_query"])
        self.assertIsNone(app.session_state["last_retrieval_response"])
        self.assertIsNone(app.session_state["last_orchestration_response"])
        self.assertEqual(
            app.session_state["last_activity"],
            "No searches in this conversation",
        )
        self.assertEqual(app.session_state["conversations"][0], previous_conversation)
        self.assertEqual(app.session_state["conversations"][1]["turns"], [])
        self.assertEqual(app.session_state["conversations"][1]["memory"], [])
        self.assertIsNone(
            app.session_state["conversations"][1]["pending_clarification"]
        )
        clear_knowledge_base.assert_not_called()
        add_chunks.assert_not_called()
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
