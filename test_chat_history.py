"""Offline tests for persistent chat-history storage and exports."""
from __future__ import annotations

import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import chat_history
from pypdf import PdfReader


class ChatHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent / "work")
        self.database = Path(self.temporary.name) / "chat_history.db"
        chat_history.initialize_database(self.database)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_save_open_search_and_rename_conversation(self) -> None:
        conversation_id = chat_history.new_conversation_id()
        chat_history.save_exchange(
            conversation_id,
            "What is the attendance requirement?",
            "The attendance requirement is in the handbook. [Source 1]",
            [{"source": "attendance.pdf", "page": 12, "text": "ignored in history"}],
            self.database,
        )
        conversations = chat_history.list_conversations("attendance", self.database)
        self.assertEqual(len(conversations), 1)
        self.assertEqual(conversations[0]["conversation_id"], conversation_id)
        self.assertEqual(conversations[0]["title"], "What is the attendance requirement?")
        self.assertEqual(conversations[0]["message_count"], 2)

        messages = chat_history.get_messages(conversation_id, self.database)
        self.assertEqual([message["role"] for message in messages], ["user", "assistant"])
        self.assertEqual(messages[1]["sources"], [{"source": "attendance.pdf", "page": 12}])

        # Reinitializing simulates the next Streamlit application start.
        chat_history.initialize_database(self.database)
        self.assertEqual(len(chat_history.get_messages(conversation_id, self.database)), 2)

        chat_history.rename_conversation(conversation_id, "Attendance guidance", self.database)
        self.assertEqual(chat_history.list_conversations("guidance", self.database)[0]["title"], "Attendance guidance")

    def test_delete_and_clear_only_history_rows(self) -> None:
        first, second = chat_history.new_conversation_id(), chat_history.new_conversation_id()
        chat_history.save_exchange(first, "First question", "First answer", [], self.database)
        chat_history.save_exchange(second, "Second question", "Second answer", [], self.database)
        chat_history.delete_conversation(first, self.database)
        self.assertEqual([item["conversation_id"] for item in chat_history.list_conversations(database_path=self.database)], [second])
        chat_history.clear_conversations(self.database)
        self.assertEqual(chat_history.list_conversations(database_path=self.database), [])

    def test_pdf_export_contains_a_readable_transcript(self) -> None:
        payload = chat_history.conversation_pdf(
            "Academic chat",
            "2026-11-27T10:00:00+00:00",
            [
                {"role": "user", "content": "When is the examination?", "sources": []},
                {
                    "role": "assistant",
                    "content": "See the examination schedule. [Source 1]",
                    "sources": [{"source": "examination.pdf", "page": 7}],
                },
            ],
        )
        self.assertTrue(payload.startswith(b"%PDF"))
        self.assertGreater(len(payload), 500)
        exported_text = "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(payload)).pages)
        self.assertIn("University Academic AI Assistant", exported_text)
        self.assertIn("When is the examination?", exported_text)
        self.assertIn("examination.pdf", exported_text)


if __name__ == "__main__":
    unittest.main()
