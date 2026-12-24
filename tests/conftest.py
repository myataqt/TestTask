from __future__ import annotations

import io
from pathlib import Path

import pytest
from docx import Document

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "demo_documents"

KOBS = "Кодекс Республики Беларусь о браке и семье.docx"
UK = "Уголовный кодекс Республики Беларусь.docx"
TK = "Трудовой кодекс Республики Беларусь.docx"
GK = "Гражданский кодекс Республики Беларусь.docx"
ADMIN = "Кодекс Республики Беларусь об административных правонарушениях.docx"
TAX = "НАЛОГОВЫЙ КОДЕКС РЕСПУБЛИКИ БЕЛАРУСЬ.docx"
DEMO_FILENAMES = (KOBS, UK, TK, GK, ADMIN, TAX)


def demo_bytes(filename: str) -> bytes:
    return (DEMO_DIR / filename).read_bytes()


def split_chunk(text: str) -> tuple[str, str]:
    """Возвращает (контекстный заголовок, текст фрагмента)."""
    header, separator, body = text.partition("\n")
    assert separator, f"Фрагмент без перевода строки после контекста: {text!r}"
    assert header.strip(), "Пустой контекстный заголовок"
    assert body.strip(), "Пустой текст фрагмента"
    return header, body


def normalize(text: str) -> str:
    return " ".join(text.split())


def make_docx(paragraphs: list[str] | None = None, tables: list[list[list[str]]] | None = None) -> bytes:
    document = Document()
    for text in paragraphs or []:
        document.add_paragraph(text)
    for table_rows in tables or []:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for row_index, row in enumerate(table_rows):
            for column_index, value in enumerate(row):
                table.cell(row_index, column_index).text = value
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def article_body_from_docx(data: bytes, heading: str) -> str:
    """Достаёт текст статьи из .docx для сверки полноты (берёт последнее вхождение заголовка)."""
    import re

    document = Document(io.BytesIO(data))
    paragraphs = [" ".join(p.text.split()) for p in document.paragraphs]
    indexes = [i for i, text in enumerate(paragraphs) if text == heading]
    assert indexes, f"Заголовок не найден: {heading}"
    start = indexes[-1]
    collected: list[str] = []
    for text in paragraphs[start + 1 :]:
        if not text:
            continue
        if re.match(r"^Статья\s+\d", text) or re.match(
            r"^(ГЛАВА|Глава|РАЗДЕЛ|Раздел|ПОДРАЗДЕЛ|Подраздел)\b", text
        ):
            break
        collected.append(text)
    return " ".join(collected)


@pytest.fixture(scope="session")
def demo_chunks() -> list[str]:
    from app.chunking import chunk_docx

    chunks: list[str] = []
    for path in sorted(DEMO_DIR.glob("*.docx")):
        chunks.extend(chunk_docx(path.read_bytes(), filename=path.name))
    return chunks
