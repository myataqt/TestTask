from __future__ import annotations

import pytest

from app.ask import (
    NO_DOCUMENTS_MESSAGE,
    NO_INFO_MESSAGE,
    AskService,
    AskServiceError,
    build_messages,
)
from app.storage import StoredChunk


def make_chunk(text: str, ordinal: int = 0) -> StoredChunk:
    return StoredChunk(
        id=1,
        document_id=1,
        filename="Уголовный кодекс Республики Беларусь.docx",
        ordinal=ordinal,
        text=text,
        embedding=[0.1, 0.2],
    )


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.queries = []

    def retrieve(self, query: str):
        self.queries.append(query)
        return list(self.chunks)

    def has_chunks(self) -> bool:
        return bool(self.chunks)


class RecordingLLM:
    def __init__(self, answer: str):
        self.answer = answer
        self.messages = []

    def generate(self, messages):
        self.messages.append(messages)
        return self.answer


CONTEXTUAL_TEXT = (
    "Документ: «Уголовный кодекс Республики Беларусь». "
    "РАЗДЕЛ VIII. ПРЕСТУПЛЕНИЯ ПРОТИВ СОБСТВЕННОСТИ... "
    "ГЛАВА 25. Преступления против порядка осуществления экономической деятельности. "
    "Статья 221. Изготовление, хранение либо сбыт поддельных денег или ценных бумаг\n"
    "2. Те же действия, совершенные повторно, либо организованной группой, либо в особо крупном размере, – "
    "наказываются лишением свободы на срок от пяти до пятнадцати лет со штрафом."
)


def test_build_messages_passes_contextual_fragments_and_rules_against_merging_articles():
    chunk = make_chunk(CONTEXTUAL_TEXT)
    messages = build_messages("что предусмотрено за изготовление поддельных денег организованной группой", [chunk])

    assert len(messages) == 2
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert "Статья 221. Изготовление, хранение либо сбыт поддельных денег или ценных бумаг" in user
    assert "от пяти до пятнадцати лет со штрафом" in user
    assert "что предусмотрено за изготовление поддельных денег организованной группой" in user

    lowered = system.lower()
    assert "номер статьи" in lowered
    assert "контекст" in lowered
    assert "не смешивай" in lowered
    assert NO_INFO_MESSAGE in system


def test_ask_passes_context_to_llm_and_returns_sources():
    chunk = make_chunk(CONTEXTUAL_TEXT, ordinal=2)
    retriever = FakeRetriever([chunk])
    llm = RecordingLLM("Лишение свободы на срок от пяти до пятнадцати лет со штрафом.")
    service = AskService(retriever, llm)

    result = service.ask("  что предусмотрено за изготовление поддельных денег организованной группой  ")

    assert result.answer == "Лишение свободы на срок от пяти до пятнадцати лет со штрафом."
    assert result.sources == [chunk]
    assert retriever.queries == ["что предусмотрено за изготовление поддельных денег организованной группой"]
    assert len(llm.messages) == 1
    assert CONTEXTUAL_TEXT in llm.messages[0][1]["content"]


def test_no_info_answer_from_llm_returns_no_sources():
    chunk = make_chunk(CONTEXTUAL_TEXT)
    service = AskService(
        FakeRetriever([chunk]),
        RecordingLLM("в загруженных документах нет информации для ответа на этот вопрос"),
    )

    result = service.ask("Как приготовить борщ?")

    assert result.answer == NO_INFO_MESSAGE
    assert result.sources == []


def test_no_sources_and_no_chunks_raises_no_documents_error():
    service = AskService(FakeRetriever([]), RecordingLLM("не должно вызываться"))

    with pytest.raises(AskServiceError) as exc_info:
        service.ask("вопрос")

    assert exc_info.value.message == NO_DOCUMENTS_MESSAGE
    assert exc_info.value.status_code == 400


def test_empty_question_is_rejected_before_retrieval():
    retriever = FakeRetriever([])
    service = AskService(retriever, RecordingLLM(""))

    with pytest.raises(AskServiceError) as exc_info:
        service.ask("   ")

    assert exc_info.value.status_code == 400
    assert retriever.queries == []
