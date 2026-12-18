"""Tests for structure-aware document extraction, chunking, and metadata storage."""

from io import BytesIO
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from docx import Document

from evaluation.build_corpus import CORPUS_DIR, _write_simple_pdf, build_corpus
from src.document_loader import document_from_text, extract_document, extract_text
from src.document_structures import DocumentChunk
from src.text_chunker import split_document, split_text
from src import vector_store


class _Vector(list):
    def tolist(self) -> list[float]:
        return list(self)


class _Batch(list):
    def tolist(self) -> list[list[float]]:
        return [list(row) for row in self]


class _FakeEmbeddingModel:
    def encode(self, texts: list[str], normalize_embeddings: bool) -> _Batch:
        return _Batch(_Vector([1.0, 0.0]) for _ in texts)


class StructureAwareIngestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build_corpus()

    def test_pdf_preserves_pages_headings_paragraphs_and_locations(self) -> None:
        sections = tuple(
            (
                f"SECTION {index}",
                " ".join(
                    f"Sentence {sentence} describes the procedure in detail."
                    for sentence in range(10)
                ),
            )
            for index in range(1, 8)
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "long-guide.pdf"
            _write_simple_pdf(path, sections)
            document = extract_document(path.name, path.read_bytes())

        pages = {block.page for block in document.blocks}
        self.assertGreaterEqual(len(pages), 2)
        self.assertTrue(all(page is not None for page in pages))
        paragraph = next(block for block in document.blocks if block.kind == "paragraph")
        self.assertTrue(paragraph.heading_path)
        self.assertGreaterEqual(paragraph.paragraph_index, 1)

        fixture = extract_document(
            "urban_tree_canopy_guide.pdf",
            (CORPUS_DIR / "urban_tree_canopy_guide.pdf").read_bytes(),
        )
        self.assertTrue(any(block.kind == "heading" for block in fixture.blocks))
        self.assertTrue(all(block.page == 1 for block in fixture.blocks))

    def test_docx_preserves_paragraph_table_order_and_heading_hierarchy(self) -> None:
        document = Document()
        document.add_heading("Plan title", 0)
        document.add_heading("Inspection", level=1)
        document.add_paragraph("Before the schedule.")
        table = document.add_table(rows=1, cols=2)
        table.rows[0].cells[0].text = "Item"
        table.rows[0].cells[1].text = "Count"
        row = table.add_row().cells
        row[0].text = "Valves"
        row[1].text = "0007"
        document.add_paragraph("After the schedule.")
        buffer = BytesIO()
        document.save(buffer)

        extracted = extract_document("ordered.docx", buffer.getvalue())
        texts = [block.text for block in extracted.blocks]
        before_index = texts.index("Before the schedule.")
        header_index = next(
            index for index, block in enumerate(extracted.blocks)
            if block.kind == "table_header"
        )
        record_index = next(
            index for index, block in enumerate(extracted.blocks)
            if block.kind == "table_row"
        )
        after_index = texts.index("After the schedule.")

        self.assertLess(before_index, header_index)
        self.assertLess(header_index, record_index)
        self.assertLess(record_index, after_index)
        record = extracted.blocks[record_index]
        self.assertEqual(record.heading_path, ("Plan title", "Inspection"))
        self.assertEqual(record.column_headers, ("Item", "Count"))
        self.assertEqual(record.cell_values, ("Valves", "0007"))
        self.assertIn("Count: 0007", record.text)

        fixture_text = extract_text(
            "community_water_plan.docx",
            (CORPUS_DIR / "community_water_plan.docx").read_bytes(),
        )
        self.assertLess(
            fixture_text.index("Inspection schedule"),
            fixture_text.index("Component: Roof screen"),
        )

    def test_txt_preserves_headings_paragraphs_and_list_items(self) -> None:
        text = (
            "# Procedure\n"
            "The first paragraph wraps\nacross two lines.\n\n"
            "A distinct second paragraph.\n\n"
            "1. Confirm the location.\n"
            "Continue with the same step.\n"
            "2. Record the result."
        )
        document = document_from_text(text, "procedure.txt")
        content_blocks = [
            block for block in document.blocks if block.kind != "heading"
        ]

        self.assertEqual(document.blocks[0].text, "Procedure")
        self.assertEqual(
            [block.kind for block in content_blocks],
            ["paragraph", "paragraph", "list_item", "list_item"],
        )
        self.assertEqual(
            content_blocks[0].text,
            "The first paragraph wraps across two lines.",
        )
        self.assertEqual(content_blocks[2].text, "1. Confirm the location. Continue with the same step.")
        self.assertEqual(content_blocks[0].heading_path, ("Procedure",))
        self.assertNotEqual(content_blocks[0].text, content_blocks[1].text)

    def test_csv_retains_headers_row_relationships_and_numeric_strings(self) -> None:
        content = (
            "period,amount,note\n"
            'Q1,000123,"Added, then checked"\n'
        ).encode("utf-8")
        document = extract_document("metrics.csv", content)
        header, row = document.blocks

        self.assertEqual(header.kind, "table_header")
        self.assertEqual(row.kind, "table_row")
        self.assertEqual(row.column_headers, ("period", "amount", "note"))
        self.assertEqual(row.cell_values, ("Q1", "000123", "Added, then checked"))
        self.assertIn("amount: 000123", row.text)
        self.assertEqual(row.row_index, 1)

        chunks = split_document(document)
        self.assertEqual(len(chunks), 1)
        self.assertIn("Table columns: period, amount, note", chunks[0].embedding_text)
        self.assertEqual(chunks[0].metadata["row_positions"], [1])
        self.assertEqual(chunks[0].metadata["cell_values"], [["Q1", "000123", "Added, then checked"]])

    def test_chunking_keeps_paragraphs_sentences_and_section_metadata(self) -> None:
        document = document_from_text(
            "Methods\n"
            "First sentence. Second sentence. Third sentence. Fourth sentence.\n\n"
            "Results\n"
            "A separate paragraph."
        )
        chunks = split_document(document, chunk_size=35, overlap=20)
        method_chunks = [
            chunk for chunk in chunks
            if chunk.metadata["section"] == "Methods"
        ]
        result_chunks = [
            chunk for chunk in chunks
            if chunk.metadata["section"] == "Results"
        ]

        self.assertGreaterEqual(len(method_chunks), 2)
        self.assertEqual(len(result_chunks), 1)
        self.assertTrue(
            all(chunk.metadata["heading_path"] == ["Methods"] for chunk in method_chunks)
        )
        self.assertTrue(all(chunk.text.endswith(".") for chunk in chunks))
        self.assertTrue(
            any(
                left.text.endswith("Second sentence.")
                and right.text.startswith("Second sentence.")
                for left, right in zip(method_chunks, method_chunks[1:])
            )
        )
        self.assertEqual(
            split_text("One paragraph.\n\nAnother paragraph."),
            ["One paragraph.", "Another paragraph."],
        )

    def test_single_overlong_sentence_is_not_split_into_fragments(self) -> None:
        sentence = " ".join(["A complete sentence has many words"] * 8) + "."
        chunks = split_text(sentence, chunk_size=40, overlap=5)

        self.assertEqual(chunks, [sentence])

    def test_additive_schema_migration_preserves_legacy_rows_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "legacy.db"
            connection = sqlite3.connect(database_path)
            try:
                connection.execute(
                    """
                    CREATE TABLE knowledge_chunks (
                        id TEXT PRIMARY KEY,
                        source TEXT,
                        chunk_index INTEGER,
                        content TEXT,
                        embedding TEXT
                    )
                    """
                )
                connection.execute(
                    "INSERT INTO knowledge_chunks VALUES (?, ?, ?, ?, ?)",
                    ("legacy-id", "legacy.txt", 0, "Legacy passage", "[1.0, 0.0]"),
                )
                connection.commit()
            finally:
                connection.close()

            chunk = DocumentChunk(
                text="Count: 0007",
                embedding_text="Inspection > Count: 0007",
                metadata={
                    "page": 2,
                    "section": "Inspection",
                    "heading_path": ["Plan", "Inspection"],
                    "paragraph_positions": [3],
                },
            )
            with (
                patch.object(vector_store, "DB_PATH", database_path),
                patch.object(vector_store, "_get_model", return_value=_FakeEmbeddingModel()),
            ):
                vector_store.add_chunks([chunk], "new.docx")
                results = vector_store.search_chunks("count", top_k=None)

            self.assertEqual({result["chunk_id"] for result in results}, {
                "legacy-id",
                next(result["chunk_id"] for result in results if result["source"] == "new.docx"),
            })
            new_result = next(result for result in results if result["source"] == "new.docx")
            self.assertEqual(new_result["page"], 2)
            self.assertEqual(new_result["section"], "Inspection")
            self.assertTrue(new_result["text"].startswith("Inspection Count: 0007"))
            self.assertEqual(new_result["metadata"]["heading_path"], ["Plan", "Inspection"])

            connection = sqlite3.connect(database_path)
            try:
                columns = {
                    row[1] for row in connection.execute("PRAGMA table_info(knowledge_chunks)")
                }
                legacy = connection.execute(
                    "SELECT content, embedding FROM knowledge_chunks WHERE id = 'legacy-id'"
                ).fetchone()
                count = connection.execute(
                    "SELECT COUNT(*) FROM knowledge_chunks"
                ).fetchone()[0]
            finally:
                connection.close()
            self.assertTrue({"metadata", "embedding_model"}.issubset(columns))
            self.assertEqual(legacy, ("Legacy passage", "[1.0, 0.0]"))
            self.assertEqual(count, 2)

    def test_incompatible_embedding_models_are_not_searched_together(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "incompatible.db"
            connection = sqlite3.connect(database_path)
            try:
                connection.execute(
                    """
                    CREATE TABLE knowledge_chunks (
                        id TEXT PRIMARY KEY, source TEXT, chunk_index INTEGER,
                        content TEXT, embedding TEXT, metadata TEXT,
                        embedding_model TEXT
                    )
                    """
                )
                connection.execute(
                    "INSERT INTO knowledge_chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ("other", "old-model.txt", 0, "Old vector", "[1.0, 0.0]", "{}", "other-model"),
                )
                connection.commit()
            finally:
                connection.close()

            with (
                patch.object(vector_store, "DB_PATH", database_path),
                patch.object(vector_store, "_get_model", return_value=_FakeEmbeddingModel()),
            ):
                with self.assertRaisesRegex(RuntimeError, "different model"):
                    vector_store.search_chunks("query")


if __name__ == "__main__":
    unittest.main()
