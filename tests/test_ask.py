from __future__ import annotations

import pytest

from app.ask import (
    NO_DOCUMENTS_MESSAGE,
    NO_INFO_MESSAGE,
    SYSTEM_PROMPT,
    AskService,
    AskServiceError,
    _is_no_info_answer,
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


def test_system_prompt_has_no_hardcoded_articles_and_uses_fragment_headers():
    prompt = SYSTEM_PROMPT.casefold()
    for article in ("30", "33", "321"):
        assert f"статью {article}" not in prompt
        assert f"статья {article}" not in prompt
        assert f"статьей {article}" not in prompt
    assert "перевод" not in prompt
    assert "другую местность" not in prompt
    assert "согласи" not in prompt
    assert "из заголовка того фрагмента" in prompt
    assert "номер статьи и название кодекса" in prompt


def test_system_prompt_requires_conditions_exceptions_and_subjects():
    prompt = SYSTEM_PROMPT.casefold()

    assert "условия" in prompt
    assert "исключения" in prompt
    assert "оговорки" in prompt
    assert "субъектов действия" in prompt
    assert "не смешивай разные правовые режимы" in prompt


def test_build_messages_does_not_inject_question_specific_rules():
    chunk = make_chunk(CONTEXTUAL_TEXT)
    question = "Можно ли временно перевести работника в другую местность без его согласия?"
    messages = build_messages(question, [chunk])

    assert len(messages) == 2
    assert messages[1]["content"].endswith(f"Вопрос пользователя: {question}")
    assert "Фокус вопроса" not in messages[1]["content"]
    assert chunk.text in messages[1]["content"]


def test_build_messages_passes_contextual_fragments_and_question():
    chunk = make_chunk(CONTEXTUAL_TEXT)
    question = "что предусмотрено за изготовление поддельных денег организованной группой"
    messages = build_messages(question, [chunk])

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[0]["content"]
    assert messages[1]["role"] == "user"
    user = messages[1]["content"]
    assert "Статья 221. Изготовление, хранение либо сбыт поддельных денег или ценных бумаг" in user
    assert "от пяти до пятнадцати лет со штрафом" in user
    assert question in user


def test_ask_passes_context_to_mock_llm_and_returns_its_answer_with_sources():
    chunk = make_chunk(CONTEXTUAL_TEXT, ordinal=1)
    question = "что предусмотрено за изготовление поддельных денег организованной группой"
    answer = "За изготовление поддельных денег организованной группой предусмотрено лишение свободы (статья 221 УК)."
    llm = RecordingLLM(answer)

    result = AskService(FakeRetriever([chunk]), llm).ask(question)

    assert result.answer == answer
    assert result.sources == [chunk]
    assert len(llm.messages) == 1
    system_message, user_message = llm.messages[0]
    assert system_message["role"] == "system"
    assert user_message["role"] == "user"
    assert CONTEXTUAL_TEXT in user_message["content"]
    assert question in user_message["content"]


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


@pytest.mark.parametrize(
    "answer",
    [
        (
            "Статья 777 Кодекса об административных правонарушениях не упоминается "
            "в предоставленном фрагменте, поэтому в нем нет информации о наказании."
        ),
        "В предоставленном фрагменте нет информации по этому вопросу.",
        "Такая статья отсутствует в документе.",
        "В загруженных документах нет сведений для ответа на этот вопрос.",
        "Ответа на этот вопрос нет: в тексте отсутствуют данные о норме.",
    ],
)
def test_absence_of_norm_answers_are_recognized_as_no_info(answer):
    assert _is_no_info_answer(answer) is True


@pytest.mark.parametrize(
    "answer",
    [
        "Нет, перевод в другую местность допускается только с согласия работника.",
        "Нет, при перемещении согласие работника не требуется.",
        "Нет, временный перевод допускается только с письменного согласия работника.",
        "Нет, статья 30 Трудового кодекса: перевод допускается только с согласия работника.",
        "Нет, действие в состоянии крайней необходимости не является преступлением.",
        "Да, работник вправе расторгнуть договор по соглашению сторон.",
        "Штраф за данное деяние не предусмотрен статьей 221 Уголовного кодекса.",
        "Уголовная ответственность за это не предусмотрена.",
        "Нет, в Налоговом кодексе Республики Беларусь нет налога на владение драконами.",
    ],
)
def test_substantive_negative_legal_answers_are_not_no_info(answer):
    assert _is_no_info_answer(answer) is False


def test_expanded_no_info_answers_drop_sources_in_ask_service():
    chunk = make_chunk(CONTEXTUAL_TEXT)
    answer = "В предоставленном фрагменте нет информации по этому вопросу."
    service = AskService(FakeRetriever([chunk]), RecordingLLM(answer))

    result = service.ask("Есть ли налог на драконов?")

    assert result.answer == NO_INFO_MESSAGE
    assert result.sources == []


def test_substantive_negative_legal_answer_keeps_sources():
    chunk = make_chunk(CONTEXTUAL_TEXT)
    answer = "Штраф за данное деяние не предусмотрен статьей 221 Уголовного кодекса."
    service = AskService(FakeRetriever([chunk]), RecordingLLM(answer))

    result = service.ask("Предусмотрен ли штраф за изготовление поддельных денег?")

    assert result.answer == answer
    assert result.sources == [chunk]


def test_empty_question_is_rejected_before_retrieval():
    retriever = FakeRetriever([])
    service = AskService(retriever, RecordingLLM(""))

    with pytest.raises(AskServiceError) as exc_info:
        service.ask("   ")

    assert exc_info.value.status_code == 400
    assert retriever.queries == []
