from __future__ import annotations

import re

import pytest

from app.chunking import DocumentExtractionError, _split_sentences, chunk_docx
from tests.conftest import (
    ADMIN,
    DEMO_FILENAMES,
    GK,
    KOBS,
    TAX,
    TK,
    UK,
    article_body_from_docx,
    demo_bytes,
    make_docx,
    normalize,
    split_chunk,
)

HEADING_LINE = re.compile(
    r"^(Статья\s+\d|(?:ГЛАВА|Глава|РАЗДЕЛ|Раздел|ПОДРАЗДЕЛ|Подраздел)\s+(?:[IVXLCDM]+|\d+)|§\s*\d)"
)
TOC_MARKERS = {"СОДЕРЖАНИЕ", "ОГЛАВЛЕНИЕ"}
SUBHEADING_LINE = re.compile(r"^\d+\.\s+[А-ЯЁа-яё][^.;:!?]{0,80}$")


def chunks_with_header(chunks: list[str], title: str) -> list[str]:
    return [chunk for chunk in chunks if title in split_chunk(chunk)[0]]


def article_chunks(chunks: list[str], title: str) -> list[tuple[str, str]]:
    return [split_chunk(chunk) for chunk in chunks_with_header(chunks, title)]


def test_kobs_article_190_has_full_context_and_text():
    chunks = chunk_docx(demo_bytes(KOBS), filename=KOBS)
    matches = article_chunks(chunks, "Статья 190. Обязанности ребенка вне семьи")
    assert matches, "Не найдены фрагменты статьи 190 КоБС"
    headers = [header for header, _ in matches]
    bodies = " ".join(body for _, body in matches)
    assert "Кодекс Республики Беларусь о браке и семье" in headers[0]
    assert "РАЗДЕЛ IV" in headers[0]
    assert "ГЛАВА 16" in headers[0]
    assert "Ребенок обязан уважать историко-культурное наследие" in bodies
    assert "бережно относиться к природе" in bodies


def test_toc_is_excluded_and_every_chunk_has_substantive_body():
    for filename in DEMO_FILENAMES:
        chunks = chunk_docx(demo_bytes(filename), filename=filename)
        assert chunks, f"Нет фрагментов для {filename}"
        for chunk in chunks:
            header, body = split_chunk(chunk)
            # У каждого фрагмента демо-кодексов есть контекст: статья, примечания к главе/разделу
            # или раздел/глава/подраздел/часть для служебных заключительных положений.
            assert any(
                marker in header
                for marker in ("Статья ", "Примечания к главе", "Примечания к разделу", "Раздел:", "Глава:", "Подраздел:")
            ), f"Фрагмент без контекста в {filename}: {header!r}"
            assert header.strip().rstrip(".:").upper() not in TOC_MARKERS
            # В теле не должно быть строк-заголовков статей (они ушли в контекстный заголовок,
            # а строки оглавления не должны индексироваться как самостоятельный текст).
            body_lines = [line.strip() for line in body.splitlines() if line.strip()]
            assert body_lines
            for line in body_lines:
                assert line.strip().rstrip(".:").upper() not in TOC_MARKERS
                assert not re.match(r"^Статья\s+\d", line), (
                    f"В теле фрагмента осталась строка заголовка/оглавления: {line!r}"
                )
                assert not HEADING_LINE.match(line), (
                    f"В теле фрагмента остался структурный заголовок: {line!r}"
                )
            substantive = [
                line
                for line in body_lines
                if not HEADING_LINE.match(line) and not SUBHEADING_LINE.match(line)
            ]
            assert substantive, f"Фрагмент состоит только из заголовков/подзаголовков: {chunk!r}"


def test_uk_article_221_contains_both_parts_and_not_mixed_with_other_articles():
    chunks = chunk_docx(demo_bytes(UK), filename=UK)
    title = "Статья 221. Изготовление, хранение либо сбыт поддельных денег или ценных бумаг"
    matches = article_chunks(chunks, title)
    assert matches, "Не найдены фрагменты статьи 221 УК"
    bodies = " ".join(body for _, body in matches)
    assert "Изготовление или хранение с целью сбыта" in bodies
    assert "организованной группой" in bodies
    assert "лишением свободы на срок от пяти до пятнадцати лет со штрафом" in bodies
    for header, body in matches:
        assert "Статья 221." in header
        assert "Незаконный оборот платежных инструментов" not in body
        assert "Нарушение правил о сделках с драгоценными металлами" not in body
        assert "Статья 222." not in header
        assert "Статья 223." not in header


def test_tk_articles_31_32_and_321_have_distinct_contexts_and_texts():
    chunks = chunk_docx(demo_bytes(TK), filename=TK)
    titles = {
        "31": "Статья 31. Перемещение",
        "32": "Статья 32. Изменение существенных условий труда",
        "321": "Статья 321. Временный перевод",
    }
    headers_by_key = {}
    bodies_by_key = {}
    for key, title in titles.items():
        matches = article_chunks(chunks, title)
        assert matches, f"Не найдены фрагменты {title}"
        headers_by_key[key] = {header for header, _ in matches}
        bodies_by_key[key] = " ".join(body for _, body in matches)

    assert "Перемещением признается поручение нанимателем работнику прежней работы" in bodies_by_key["31"]
    assert "Изменением существенных условий труда признается" in bodies_by_key["32"]
    assert "Наниматель имеет право временно перевести работника на другую работу" in bodies_by_key["321"]
    assert "письменного согласия работника" in bodies_by_key["321"]

    all_headers = [header for group in headers_by_key.values() for header in group]
    assert len(set(all_headers)) == len(all_headers)
    assert headers_by_key["31"].isdisjoint(headers_by_key["32"])
    assert headers_by_key["31"].isdisjoint(headers_by_key["321"])
    assert headers_by_key["32"].isdisjoint(headers_by_key["321"])
    # Нормы разных статей не склеены в один фрагмент.
    for chunk in chunks:
        header, body = split_chunk(chunk)
        if "Статья 31. Перемещение" in header:
            assert "Статья 32. Изменение существенных условий труда" not in body
            assert "Временный перевод" not in body
        if "Статья 321. Временный перевод" in header:
            assert "Статья 31. Перемещение" not in body
            assert "Статья 32. Изменение существенных условий труда" not in body


@pytest.mark.parametrize(
    ("filename", "title"),
    [
        (KOBS, "Статья 175. Договор патронатного воспитания"),
        (TK, "Статья 321. Временный перевод"),
    ],
)
def test_long_article_split_by_sentences_repeats_context_and_preserves_text(filename, title):
    data = demo_bytes(filename)
    chunks = chunk_docx(data, filename=filename, chunk_size=800)
    matches = article_chunks(chunks, title)
    assert len(matches) > 1, f"Ожидалось разбиение длинной статьи {title} на несколько фрагментов"

    part_pattern = re.compile(r"(?i)часть\s+(\d+)\s+из\s+(\d+)")
    parts = []
    bodies = []
    for header, body in matches:
        assert title in header
        part_match = part_pattern.search(header)
        assert part_match, f"В заголовке фрагмента нет номера части: {header!r}"
        parts.append(int(part_match.group(1)))
        assert int(part_match.group(2)) == len(matches)
        assert len(body) <= 800, f"Текст фрагмента длиннее лимита: {len(body)}"
        assert re.search(r"[.!?…:;–-]$", body), f"Фрагмент обрывается не на границе предложения: {body!r}"
        bodies.append(body)

    assert parts == list(range(1, len(matches) + 1))
    expected = article_body_from_docx(data, title)
    assert normalize(" ".join(bodies)) == normalize(expected)


def test_single_long_sentence_is_split_without_losing_characters_or_words():
    words = [f"слово{i}" for i in range(1, 121)]
    long_sentence = " ".join(words) + "."
    data = make_docx(["Тестовый документ", "Статья 1. Длинное предложение", long_sentence])
    chunks = chunk_docx(data, filename="test.docx", chunk_size=300)
    assert len(chunks) > 1
    bodies = []
    for chunk in chunks:
        header, body = split_chunk(chunk)
        assert "Тестовый документ" in header
        assert "Статья 1. Длинное предложение" in header
        assert len(body) <= 300
        bodies.append(body)
    assert normalize(" ".join(bodies)) == long_sentence


def test_tables_text_is_included_in_document_order():
    data = make_docx(
        ["Документ с таблицей", "Статья 1. Таблица", "Текст перед таблицей."],
        tables=[[["Ячейка один", "Ячейка два"], ["Ячейка три", "Ячейка четыре"]]],
    )
    chunks = chunk_docx(data, filename="table.docx")
    header, body = split_chunk(chunks[0])
    assert "Статья 1. Таблица" in header
    positions = [body.index(value) for value in ("Текст перед таблицей", "Ячейка один", "Ячейка два", "Ячейка три", "Ячейка четыре")]
    assert positions == sorted(positions)


def test_document_without_articles_uses_fallback_with_document_context():
    data = make_docx(
        ["Простой документ", "Первое предложение. Второе предложение. Третье предложение."]
    )
    chunks = chunk_docx(data, filename="plain.docx")
    assert chunks
    for chunk in chunks:
        header, _ = split_chunk(chunk)
        assert "Простой документ" in header or "plain" in header
    bodies = " ".join(split_chunk(chunk)[1] for chunk in chunks)
    assert "Первое предложение." in bodies
    assert "Второе предложение." in bodies
    assert "Третье предложение." in bodies


def test_empty_and_broken_docx_raise_extraction_error():
    with pytest.raises(DocumentExtractionError):
        chunk_docx(b"", filename="empty.docx")
    with pytest.raises(DocumentExtractionError):
        chunk_docx(b"not a docx", filename="broken.docx")


def test_sentence_split_keeps_legal_abbreviations_and_initials_intact():
    text = (
        "Согласно «ст. 33 ТК» временный перевод допускается только с согласия работника. "
        "В ч. 1 ст. 321, п. 2, гл. 3 и абз. 4 указаны случаи; № 5 уточняет порядок. "
        "А. С. Пушкин упоминается в примере."
    )

    sentences = _split_sentences([text])

    assert sentences == [
        "Согласно «ст. 33 ТК» временный перевод допускается только с согласия работника.",
        "В ч. 1 ст. 321, п. 2, гл. 3 и абз. 4 указаны случаи; № 5 уточняет порядок.",
        "А. С. Пушкин упоминается в примере.",
    ]
