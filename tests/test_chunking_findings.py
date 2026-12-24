from __future__ import annotations

import io
import re

import pytest
from docx import Document

from app.chunking import chunk_docx
from tests.conftest import (
    ADMIN,
    DEMO_FILENAMES,
    GK,
    TAX,
    UK,
    demo_bytes,
    make_docx,
    normalize,
    split_chunk,
)


def _docx_with_styled_article(style: str | None, bold: bool, heading: str) -> bytes:
    document = Document()
    document.add_paragraph("Стилевой кодекс")
    document.add_paragraph("Статья 6. Предыдущая норма")
    document.add_paragraph("Текст шестой статьи.")
    paragraph = document.add_paragraph()
    run = paragraph.add_run(heading)
    if bold:
        run.bold = True
    if style:
        paragraph.style = style
    document.add_paragraph("Текст седьмой статьи.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_tax_code_preamble_and_change_history_are_not_indexed_as_norms():
    chunks = chunk_docx(demo_bytes(TAX), filename=TAX)

    assert chunks
    assert not any("Изменения и дополнения" in chunk for chunk in chunks)
    assert not any("Принят Палатой представителей" in chunk for chunk in chunks)
    for chunk in chunks:
        header, _ = split_chunk(chunk)
        assert any(
            marker in header
            for marker in (
                "Статья ",
                "Раздел:",
                "Глава:",
                "Подраздел:",
                "Примечания к главе",
                "Примечания к разделу",
            )
        ), header

    first_article = [
        split_chunk(chunk)
        for chunk in chunks
        if "Статья 1. Отношения, регулируемые настоящим Кодексом" in split_chunk(chunk)[0]
    ]
    assert first_article
    assert "ОБЩАЯ ЧАСТЬ" in first_article[0][0]
    assert "Настоящий Кодекс устанавливает систему налогов" in first_article[0][1]


@pytest.mark.parametrize(
    ("filename", "scope"),
    [
        (ADMIN, "ГЛАВА 14"),
        (ADMIN, "ГЛАВА 15"),
        (ADMIN, "ГЛАВА 18"),
        (UK, "ГЛАВА 24"),
        (UK, "РАЗДЕЛ X"),
    ],
)
def test_chapter_and_section_notes_get_explicit_context(filename, scope):
    chunks = chunk_docx(demo_bytes(filename), filename=filename)

    notes = [
        split_chunk(chunk)
        for chunk in chunks
        if split_chunk(chunk)[1].lstrip().startswith("Примечани")
        and "Статья " not in split_chunk(chunk)[0]
    ]
    matching = [header for header, _ in notes if scope in header]
    assert matching, f"Не найдены примечания к {scope}"
    for header in matching:
        assert "Примечания к главе" in header or "Примечания к разделу" in header, header
        assert "Глава:" in header or "Раздел:" in header, header


@pytest.mark.parametrize("filename", (ADMIN, UK))
def test_no_unlabelled_note_chunks_remain(filename):
    chunks = chunk_docx(demo_bytes(filename), filename=filename)

    note_chunks = [
        split_chunk(chunk)
        for chunk in chunks
        if split_chunk(chunk)[1].lstrip().startswith("Примечани")
    ]
    assert note_chunks
    for header, _ in note_chunks:
        assert "Статья " in header or "Примечания к главе" in header or "Примечания к разделу" in header, header


@pytest.mark.parametrize("filename", DEMO_FILENAMES)
def test_demo_documents_do_not_index_change_history_or_toc_lines(filename):
    chunks = chunk_docx(demo_bytes(filename), filename=filename)

    for chunk in chunks:
        header, body = split_chunk(chunk)
        assert not header.upper().startswith(("СОДЕРЖАНИЕ", "ОГЛАВЛЕНИЕ"))
        assert not body.lstrip().startswith("Изменения и дополнения:")
        assert not re.search(
            r"Закон Республики Беларусь от \d+ .*?№ \d+-З\s*\(Национальный",
            body,
        )
        assert "........" not in chunk


def test_civil_code_paragraph_sign_is_separate_from_real_subsection():
    chunks = chunk_docx(demo_bytes(GK), filename=GK)

    article_311 = [
        split_chunk(chunk)
        for chunk in chunks
        if "Статья 311. Понятие неустойки" in split_chunk(chunk)[0]
    ]
    assert article_311
    header_311 = article_311[0][0]
    assert "Подраздел: ПОДРАЗДЕЛ 1" in header_311
    assert "Параграф: § 2. Неустойка" in header_311

    for chunk in chunks:
        header = split_chunk(chunk)[0]
        assert "Подраздел: §" not in header, header


@pytest.mark.parametrize(
    ("style", "bold", "heading"),
    [
        (None, True, "Статья 7"),
        ("Heading 2", False, "Статья 7"),
        (None, True, "Статья 7 Без точки в заголовке"),
    ],
)
def test_article_heading_is_recognized_by_style_or_bold_even_without_period(style, bold, heading):
    data = _docx_with_styled_article(style, bold, heading)

    chunks = chunk_docx(data, filename="styled_article.docx")

    headers = [split_chunk(chunk)[0] for chunk in chunks]
    assert any("Статья 7" in header for header in headers), headers
    seventh = [
        split_chunk(chunk)
        for chunk in chunks
        if "Статья 7" in split_chunk(chunk)[0]
    ]
    assert seventh
    assert all("Текст седьмой статьи." in body for _, body in seventh)
    sixth = [
        split_chunk(chunk)
        for chunk in chunks
        if "Статья 6. Предыдущая норма" in split_chunk(chunk)[0]
    ]
    assert sixth
    assert all("Текст седьмой статьи." not in body for _, body in sixth)


def test_dirty_toc_with_page_numbers_and_numbered_subheadings_is_excluded():
    data = make_docx(
        [
            "Тестовый кодекс",
            "СОДЕРЖАНИЕ",
            "РАЗДЕЛ I. ОБЩИЕ ПОЛОЖЕНИЯ",
            "ГЛАВА 1. ОБЩИЕ ПОЛОЖЕНИЯ",
            "Статья 1. Первая норма .......... 5",
            "1. Общие положения",
            "Статья 2. Вторая норма .......... 6",
            "1. Ещё один подзаголовок",
            "РАЗДЕЛ I. ОБЩИЕ ПОЛОЖЕНИЯ",
            "ГЛАВА 1. ОБЩИЕ ПОЛОЖЕНИЯ",
            "Статья 1. Первая норма",
            "Текст первой нормы.",
            "Статья 2. Вторая норма",
            "Текст второй нормы.",
        ]
    )

    chunks = chunk_docx(data, filename="dirty_toc.docx")

    assert len(chunks) == 2, chunks
    first_header, first_body = split_chunk(chunks[0])
    second_header, second_body = split_chunk(chunks[1])
    assert "Статья 1. Первая норма" in first_header
    assert first_body.strip() == "Текст первой нормы."
    assert "Статья 2. Вторая норма" in second_header
    assert second_body.strip() == "Текст второй нормы."
    combined = " ".join(chunks)
    assert "....." not in combined
    assert "1. Общие положения" not in combined
    assert "1. Ещё один подзаголовок" not in combined


def test_document_without_title_keeps_first_substantive_paragraph():
    first_paragraph = (
        "Первое предложение содержит важную норму для граждан. "
        "Второе предложение уточняет порядок её применения."
    )
    data = make_docx(
        [
            first_paragraph,
            "Статья 1. Проверочная норма",
            "Текст проверочной нормы.",
        ]
    )

    chunks = chunk_docx(data, filename="no_title.docx")

    bodies = " ".join(split_chunk(chunk)[1] for chunk in chunks)
    headers = " ".join(split_chunk(chunk)[0] for chunk in chunks)
    assert normalize(first_paragraph) in normalize(bodies)
    assert "Первое предложение" not in headers


def test_first_normative_paragraph_without_period_is_not_dropped_as_title():
    first_norm = "Граждане обязаны соблюдать законодательство Республики Беларусь"
    data = make_docx([first_norm, "Статья 1. Норма", "Текст."])

    chunks = chunk_docx(data, filename="normative_first.docx")

    assert chunks
    first_header, first_body = split_chunk(chunks[0])
    assert first_norm in first_body
    assert first_norm not in first_header


def test_oversized_word_keeps_whole_body_can_exceed_limit_and_text_is_preserved():
    long_word = "слово" * 60
    sentence = f"{long_word} конец."
    data = make_docx(["Документ", "Статья 1. Длинное слово", sentence])

    chunks = chunk_docx(data, filename="longword.docx", chunk_size=100)

    bodies = [split_chunk(chunk)[1] for chunk in chunks]
    with_word = [body for body in bodies if long_word in body]
    assert with_word
    assert len(with_word[0]) > 100
    assert normalize(" ".join(bodies)) == sentence
