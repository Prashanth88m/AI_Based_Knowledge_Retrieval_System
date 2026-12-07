"""Tests for knowledge-base summary and safe clear helpers."""

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import vector_store


class KnowledgeBaseManagementTests(unittest.TestCase):
    def test_overview_and_clear(self) -> None:
        with tempfile.TemporaryDirectory() as temp_directory:
            database_path = Path(temp_directory) / "knowledge_base.db"
            with patch.object(vector_store, "DB_PATH", database_path):
                self.assertEqual(vector_store.get_knowledge_base_overview(), [])

                connection = sqlite3.connect(database_path)
                try:
                    connection.executemany(
                        """
                        INSERT INTO knowledge_chunks (id, source, chunk_index, content, embedding)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        [
                            ("a", "alpha.txt", 0, "Alpha", "[]"),
                            ("b", "alpha.txt", 1, "More alpha", "[]"),
                            ("c", "beta.pdf", 0, "Beta", "[]"),
                        ],
                    )
                    connection.commit()
                finally:
                    connection.close()

                self.assertEqual(
                    vector_store.get_knowledge_base_overview(),
                    [
                        {"source": "alpha.txt", "chunk_count": 2},
                        {"source": "beta.pdf", "chunk_count": 1},
                    ],
                )

                vector_store.clear_knowledge_base()
                self.assertEqual(vector_store.get_knowledge_base_overview(), [])


if __name__ == "__main__":
    unittest.main()
