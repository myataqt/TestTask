from __future__ import annotations

import io
import math
import re

import pytest
from docx import Document
from fastapi.testclient import TestClient

from app.ask import (
    CONSENT_FOCUS_WITH,
    CONSENT_FOCUS_WITHOUT,
    NO_INFO_MESSAGE,
    AskService,
    build_messages,
)
from app.chunking import chunk_docx
from app.config import Settings
from app.retrieval import Retriever
from app.storage import StoredChunk
from tests.conftest import (
    GK,
    KOBS,
    UK,
    demo_bytes,
    make_docx,
    normalize,
    split_chunk,
)


def _docx_with_heading(style: str | None, bold: bool, heading: str, body: str) -> bytes:
    document = Document()
    paragraph = document.add_paragraph()
    run = paragraph.add_run(heading)
    if bold:
        run.bold = True
    if style:
        paragraph.style = style
    document.add_paragraph(body)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("style,bold", [(None, True), ("Heading 1", False)])
def test_formatted_heading_is_used_as_context_not_document_title(style, bold):
    heading = "Глава первая. Общие положения"
    body = "Текст первой нормы."
    data = _docx_with_heading(style, bold, heading, body)

    chunks = chunk_docx(data, filename="styled.docx")

    assert chunks
    header, chunk_body = split_chunk(chunks[0])
    assert "Глава первая. Общие положения" in header
    assert "styled" in header or "Документ" in header
    assert heading not in header.split("Глава:", 1)[0]
    assert body in chunk_body


def test_single_paragraph_document_without_headings_is_not_empty():
    text = "Единственный абзац с текстом документа без заголовков."
    data = make_docx([text])

    chunks = chunk_docx(data, filename="single.docx")

    assert chunks
    combined = " ".join(split_chunk(chunk)[1] for chunk in chunks)
    assert text in combined
    assert "single" in split_chunk(chunks[0])[0] or "Документ" in split_chunk(chunks[0])[0]


@pytest.mark.parametrize(
    "tables",
    [
        [[["Текст в единственной ячейке таблицы"]]],
        [[["Ячейка один", "Ячейка два"]]],
    ],
)
def test_table_only_document_keeps_all_cells(tables):
    data = make_docx([], tables=tables)

    chunks = chunk_docx(data, filename="table_only.docx")

    assert chunks
    combined = " ".join(split_chunk(chunk)[1] for chunk in chunks)
    expected_cells = [cell for row in tables[0] for cell in row]
    for cell in expected_cells:
        assert cell in combined
    header = split_chunk(chunks[0])[0]
    assert "table_only" in header or "Документ" in header
    assert "Ячейка один" not in header


def test_civil_code_paragraph_headings_do_not_split_articles_or_leak_text():
    chunks = chunk_docx(demo_bytes(GK), filename=GK)

    article_62 = [split_chunk(c) for c in chunks if "Статья 62. Обращение взыскания" in split_chunk(c)[0]]
    article_602 = [split_chunk(c) for c in chunks if "Статья 602. Пользование арендованным имуществом" in split_chunk(c)[0]]
    assert len(article_62) == 1
    assert len(article_602) == 1
    body_62 = article_62[0][1]
    body_602 = article_602[0][1]
    assert "В случае, если после ликвидации юридического лица будет доказано" in body_62
    assert "1. Общие положения" not in body_62
    assert "§ 2. Хозяйственные товарищества и общества" not in body_62
    assert "Капитальный и текущий ремонт имущества, сданного в аренду по договору проката" in body_602
    assert "1. Аренда транспортного средства" not in body_602
    assert "§ 3. Аренда транспортных средств" not in body_602

    all_headers = "\n".join(split_chunk(c)[0] for c in chunks)
    assert "§ 2. Хозяйственные товарищества и общества" in all_headers
    assert "§ 3. Аренда транспортных средств" in all_headers


def test_long_word_is_not_split_between_fragments():
    long_word = "слово" * 60
    sentence = f"{long_word} конец."
    data = make_docx(["Документ", "Статья 1. Длинное слово", sentence])

    chunks = chunk_docx(data, filename="longword.docx", chunk_size=100)

    bodies = [split_chunk(chunk)[1] for chunk in chunks]
    assert any(long_word in body for body in bodies)
    assert normalize(" ".join(bodies)) == sentence


def test_first_uk_articles_have_common_part_context():
    chunks = chunk_docx(demo_bytes(UK), filename=UK)

    first = [split_chunk(c) for c in chunks if "Статья 1. Уголовный кодекс Республики Беларусь" in split_chunk(c)[0]]
    assert first
    assert "ОБЩАЯ ЧАСТЬ" in first[0][0]


def test_empty_retrieval_with_loaded_documents_returns_no_info_without_llm():
    class EmptyRetriever:
        def retrieve(self, query):
            return []

        def has_chunks(self):
            return True

    class FailingLLM:
        def generate(self, messages):
            raise AssertionError("LLM не должна вызываться, если источников нет")

    result = AskService(EmptyRetriever(), FailingLLM()).ask("вопрос не по теме")

    assert result.answer == NO_INFO_MESSAGE
    assert result.sources == []


@pytest.mark.parametrize(
    "answer",
    [
        "В загруженных документах нет информации для ответа на этот вопрос.",
        "В ЗАГРУЖЕННЫХ ДОКУМЕНТАХ НЕТ ИНФОРМАЦИИ ДЛЯ ОТВЕТА НА ЭТОТ ВОПРОС!",
        "  в загруженных документах нет информации для ответа на этот вопрос…  ",
    ],
)
def test_no_info_answer_variants_drop_sources(answer):
    class OneChunkRetriever:
        def retrieve(self, query):
            return [
                StoredChunk(
                    id=1,
                    document_id=1,
                    filename="УК.docx",
                    ordinal=0,
                    text="Документ: «УК». Статья 1. Тест\nТекст.",
                    embedding=[1.0],
                )
            ]

        def has_chunks(self):
            return True

    class FixedLLM:
        def generate(self, messages):
            return answer

    result = AskService(OneChunkRetriever(), FixedLLM()).ask("вопрос")

    assert result.answer == NO_INFO_MESSAGE
    assert result.sources == []


class _Embedder:
    def embed_query(self, text):
        return [1.0, 0.0]


class _Reranker:
    def __init__(self, scores):
        self.scores = scores
        self.passages = []

    def score(self, query, passages):
        self.passages = list(passages)
        return [self.scores.get(passage, 0.01) for passage in self.passages]


class _Storage:
    def __init__(self, chunks):
        self.chunks = chunks

    def get_all_chunks(self):
        return self.chunks

    def count_chunks(self):
        return len(self.chunks)


def test_target_at_exact_cosine_rank_20_reaches_reranker():
    chunks = []
    for index in range(40):
        angle = math.radians(index)
        chunks.append(
            StoredChunk(
                id=index + 1,
                document_id=1,
                filename="test.docx",
                ordinal=index,
                text=f"фрагмент-{index}",
                embedding=[math.cos(angle), math.sin(angle)],
            )
        )
    target = chunks[19]
    assert sum(
        1
        for chunk in chunks
        if chunk.embedding[0] > target.embedding[0]
    ) == 19
    reranker = _Reranker({target.text: 0.95})
    retriever = Retriever(_Storage(chunks), _Embedder(), reranker)

    result = retriever.retrieve("вопрос")

    assert target.text in reranker.passages
    assert [chunk.id for chunk in result] == [target.id]


def test_civil_code_numbered_subheadings_do_not_overwrite_chapter_context():
    chunks = chunk_docx(demo_bytes(GK), filename=GK)

    article_63 = [
        split_chunk(chunk)
        for chunk in chunks
        if "Статья 63. Основные положения о хозяйственных товариществах и обществах" in split_chunk(chunk)[0]
    ]
    assert article_63
    assert "ГЛАВА 4" in article_63[0][0]
    assert "Глава: 1. Общие положения" not in article_63[0][0]

    article_603 = [
        split_chunk(chunk)
        for chunk in chunks
        if "Статья 603. Договор аренды транспортного средства с экипажем" in split_chunk(chunk)[0]
    ]
    assert article_603
    assert "ГЛАВА 34" in article_603[0][0]

    for chunk in chunks:
        header = split_chunk(chunk)[0]
        assert not re.search(r"Глава:\s*\d+\.", header), header


def test_bold_document_title_does_not_become_chapter():
    document = Document()
    title = document.add_paragraph()
    run = title.add_run("Название документа")
    run.bold = True
    document.add_paragraph("Статья 1. Первая")
    document.add_paragraph("Текст первой статьи.")
    buffer = io.BytesIO()
    document.save(buffer)

    chunks = chunk_docx(buffer.getvalue(), filename="boldtitle.docx")

    headers = "\n".join(split_chunk(chunk)[0] for chunk in chunks)
    assert "Глава: Название документа" not in headers
    assert "Название документа" in headers
    article = [split_chunk(chunk) for chunk in chunks if "Статья 1. Первая" in split_chunk(chunk)[0]]
    assert article
    assert "Текст первой статьи." in article[0][1]


@pytest.mark.parametrize(
    "paragraphs",
    [
        ["Документ", "Статья 1. Норма", "1. Настоящий Кодекс вводится в действие"],
        ["Документ", "1. Настоящий Кодекс вводится в действие"],
    ],
)
def test_short_numbered_normative_paragraph_without_period_is_preserved(paragraphs):
    data = make_docx(paragraphs)

    chunks = chunk_docx(data, filename="shortnorm.docx")

    assert chunks
    combined = " ".join(split_chunk(chunk)[1] for chunk in chunks)
    assert "1. Настоящий Кодекс вводится в действие" in combined


@pytest.mark.parametrize(
    ("question", "expected_mode"),
    [
        (
            "Можно ли временно перевести работника в другую местность без его согласия?",
            "without_consent",
        ),
        (
            "Можно ли временно перевести работника в другую местность с его письменного согласия?",
            "with_consent",
        ),
        (
            "Можно ли перевести работника при наличии письменного согласия работника?",
            "with_consent",
        ),
        ("Что нужно для перевода в другую местность?", None),
    ],
)
def test_consent_question_focus_is_derived_from_question(question, expected_mode):
    from app.ask import consent_question_mode

    assert consent_question_mode(question) == expected_mode


def test_build_messages_focuses_llm_on_without_consent_and_preserves_fragments():
    chunk = StoredChunk(
        id=1,
        document_id=1,
        filename="ТК.docx",
        ordinal=0,
        text=(
            "Документ: «Трудовой кодекс». Статья 33. Временный перевод\n"
            "Временный перевод в другую местность допускается только с согласия работника."
        ),
        embedding=[1.0],
    )
    question = "Можно ли временно перевести работника в другую местность без его согласия?"
    messages = build_messages(question, [chunk])

    system = messages[0]["content"]
    user = messages[1]["content"]
    assert NO_INFO_MESSAGE in system
    assert chunk.text in user
    assert question in user
    assert CONSENT_FOCUS_WITHOUT in user
    assert CONSENT_FOCUS_WITH not in user


def test_build_messages_focuses_llm_on_with_consent_without_forcing_no():
    chunk = StoredChunk(
        id=1,
        document_id=1,
        filename="ТК.docx",
        ordinal=0,
        text=(
            "Документ: «Трудовой кодекс». Статья 33. Временный перевод\n"
            "Временный перевод в другую местность допускается только с согласия работника."
        ),
        embedding=[1.0],
    )
    question = "Можно ли временно перевести работника в другую местность с его письменного согласия?"
    messages = build_messages(question, [chunk])

    system = messages[0]["content"]
    user = messages[1]["content"]
    assert NO_INFO_MESSAGE in system
    assert chunk.text in user
    assert CONSENT_FOCUS_WITH in user
    assert CONSENT_FOCUS_WITHOUT not in user
    assert CONSENT_FOCUS_WITH != CONSENT_FOCUS_WITHOUT


@pytest.mark.parametrize(
    ("question", "expected_mode", "answer"),
    [
        (
            "Можно ли временно перевести работника в другую местность без его согласия?",
            "without_consent",
            "Нет, временный перевод в другую местность допускается только с согласия работника (статья 33 ТК).",
        ),
        (
            "Можно ли временно перевести работника в другую местность с его письменного согласия?",
            "with_consent",
            "Да, временный перевод в другую местность допускается с письменного согласия работника (статья 33 ТК).",
        ),
    ],
)
def test_ask_returns_focused_mock_llm_answer_for_both_consent_modes(
    question, expected_mode, answer
):
    from app.ask import consent_question_mode

    chunk = StoredChunk(
        id=1,
        document_id=1,
        filename="ТК.docx",
        ordinal=0,
        text=(
            "Документ: «Трудовой кодекс». Статья 33. Временный перевод\n"
            "Временный перевод в другую местность допускается только с согласия работника."
        ),
        embedding=[1.0],
    )

    class ChunkRetriever:
        def retrieve(self, query):
            return [chunk]

        def has_chunks(self):
            return True

    class RecordingLLM:
        def __init__(self):
            self.messages = []

        def generate(self, messages):
            self.messages.append(messages)
            return answer

    llm = RecordingLLM()
    result = AskService(ChunkRetriever(), llm).ask(question)

    assert consent_question_mode(question) == expected_mode
    assert result.answer == answer
    assert result.sources == [chunk]
    user = llm.messages[0][1]["content"]
    if expected_mode == "without_consent":
        assert CONSENT_FOCUS_WITHOUT in user
        assert CONSENT_FOCUS_WITH not in user
    else:
        assert CONSENT_FOCUS_WITH in user
        assert CONSENT_FOCUS_WITHOUT not in user


def test_api_ask_sources_document_page_and_download_are_integrated(tmp_path, monkeypatch):
    import app.main as main

    class FakeEmbedder:
        def __init__(self, model_name):
            pass

        def embed_documents(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    class FakeReranker:
        def __init__(self, model_name):
            pass

        def score(self, query, passages):
            return [0.9 for _ in passages]

    class FakeLLM:
        def __init__(self, *args, **kwargs):
            pass

        def generate(self, messages):
            return "Ответ по статье 1."

        def close(self):
            pass

    monkeypatch.setattr(main, "LocalE5Embedder", FakeEmbedder)
    monkeypatch.setattr(main, "LocalReranker", FakeReranker)
    monkeypatch.setattr(main, "LocalLlamaLLM", FakeLLM)
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    data = make_docx(["Тестовый кодекс", "Статья 1. Проверка", "Текст проверки для источника."])

    with TestClient(main.create_app(settings=settings)) as client:
        upload = client.post(
            "/api/documents",
            files={
                "file": (
                    "test.docx",
                    data,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert upload.status_code == 201
        document = upload.json()

        ask = client.post("/api/ask", json={"question": "что проверяет статья 1"})
        assert ask.status_code == 200
        payload = ask.json()
        assert payload["answer"] == "Ответ по статье 1."
        assert payload["sources"]
        source = payload["sources"][0]
        assert source["ordinal"] == 1
        assert "Статья 1. Проверка" in source["text"]
        assert "Текст проверки для источника." in source["text"]

        page = client.get(f"/documents/{document['id']}")
        assert page.status_code == 200
        assert 'id="fragment-1"' in page.text
        assert "Статья 1. Проверка" in page.text
        assert "Текст проверки для источника." in page.text

        file_response = client.get(f"/api/documents/{document['id']}/file")
        assert file_response.status_code == 200
        assert file_response.content == data
