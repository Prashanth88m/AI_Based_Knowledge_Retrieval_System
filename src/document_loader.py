
import csv
from io import BytesIO, StringIO
from pathlib import Path

from docx import Document
from pypdf import PdfReader


def extract_text(filename: str, file_bytes: bytes) -> str:
    """Extract text from a supported file using its extension."""
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        reader = PdfReader(BytesIO(file_bytes))
        pages = []

        for page in reader.pages:
            pages.append(page.extract_text() or "")

        text = "\n".join(pages)

    elif extension == ".docx":
        document = Document(BytesIO(file_bytes))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        table_text = []

        for table in document.tables:
            for row in table.rows:
                table_text.append(
                    " | ".join(cell.text.strip() for cell in row.cells)
                )

        text = "\n".join(paragraphs + table_text)

    elif extension == ".txt":
        text = file_bytes.decode("utf-8-sig", errors="replace")

    elif extension == ".csv":
        content = file_bytes.decode("utf-8-sig", errors="replace")
        rows = csv.reader(StringIO(content))

        text = "\n".join(
            " | ".join(cell.strip() for cell in row)
            for row in rows
        )

    else:
        raise ValueError(f"Unsupported file type: {extension}")

    # Basic whitespace normalization
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()
