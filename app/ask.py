from __future__ import annotations

from dataclasses import dataclass

from app.local_models import LLMUnavailableError
from app.retrieval import Retriever
from app.storage import StoredChunk

NO_DOCUMENTS_MESSAGE = (
    "В системе нет загруженных документов. "
    "Сначала загрузите хотя бы один документ .docx."
)
NO_INFO_MESSAGE = "В загруженных документах нет информации для ответа на этот вопрос."
LLM_ERROR_MESSAGE = "Не удалось получить ответ от локальной модели."
SEARCH_ERROR_MESSAGE = "Не удалось выполнить поиск по документам. Попробуйте ещё раз."

SYSTEM_PROMPT = (
    "Ты — ассистент по юридическим документам. Отвечай только на русском языке и только по "
    "предоставленным фрагментам.\n"
    "Порядок работы: 1) выбери 1–2 предложения из фрагментов, которые прямо отвечают на вопрос "
    "пользователя (содержат его ключевые слова); 2) сформулируй краткий ответ только по ним "
    "(не более 3 предложений, обычный текст без Markdown, списков и таблиц).\n"
    "Не пересказывай исключения и статьи, которые регулируют другие ситуации. Если вопрос "
    "спрашивает «можно ли / допускается ли» и в выбранном предложении есть слова «только с "
    "согласия» или «с письменного согласия», ответ должен начинаться с «Нет» (без согласия "
    "нельзя). На вопросы «что нужно / как поступить» отвечай по норме, не начиная с «Нет».\n"
    "Дополнительно: каждый фрагмент начинается с контекстного заголовка; номер статьи бери "
    "только из контекстного заголовка этого же фрагмента, не смешивай статьи и не подменяй "
    "термин из вопроса другим термином. Если вопрос «можно/нельзя», сначала однозначно скажи "
    "«да» или «нет» и не противоречь выводу. Если ответа нет во фрагментах, ответь ровно: "
    f"{NO_INFO_MESSAGE}\n"
)


class AskServiceError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class AskResult:
    answer: str
    sources: list[StoredChunk]


def _is_no_info_answer(answer: str) -> bool:
    # Модель может добавить точку, лишние пробелы или поменять регистр,
    # поэтому сравниваем текст в нормализованном виде, а не «символ в символ».
    trailing = " .!?…:;,"
    return (
        answer.strip().rstrip(trailing).casefold()
        == NO_INFO_MESSAGE.rstrip(trailing).casefold()
    )


def build_messages(question: str, sources: list[StoredChunk]) -> list[dict[str, str]]:
    # Нумеруем фрагменты с единицы, чтобы подписи для модели совпадали с тем, что видит пользователь.
    fragments = [
        f"[Источник {index}: документ «{chunk.filename}», фрагмент №{chunk.ordinal + 1}]\n"
        f"{chunk.text}"
        for index, chunk in enumerate(sources, start=1)
    ]
    # В одном пользовательском сообщении передаём все найденные фрагменты и сам вопрос.
    user_prompt = (
        "Фрагменты документов:\n\n"
        + "\n\n".join(fragments)
        + f"\n\nВопрос пользователя: {question}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


class AskService:
    def __init__(self, retriever: Retriever, llm, max_question_chars: int = 2000):
        self.retriever = retriever
        self.llm = llm
        self.max_question_chars = max_question_chars

    def ask(self, question: str) -> AskResult:
        # Проверяем вопрос до обращения к моделям.
        if not isinstance(question, str) or not question.strip():
            raise AskServiceError("Введите вопрос.", 400)
        clean_question = question.strip()
        if len(clean_question) > self.max_question_chars:
            raise AskServiceError(
                f"Вопрос слишком длинный (максимум {self.max_question_chars} символов).",
                400,
            )

        # Ищем подходящие фрагменты; любые сбои поиска превращаем в понятную ошибку 500.
        try:
            sources = self.retriever.retrieve(clean_question)
        except Exception as exc:
            raise AskServiceError(SEARCH_ERROR_MESSAGE, 500) from exc
        if not sources:
            # Если документы загружены, но ни один фрагмент не прошёл порог reranker'а,
            # не зовём LLM — сразу честно отвечаем, что информации нет.
            if self.retriever.has_chunks():
                return AskResult(answer=NO_INFO_MESSAGE, sources=[])
            raise AskServiceError(NO_DOCUMENTS_MESSAGE, 400)

        # Собираем промпт и просим локальную LLM сформулировать ответ.
        messages = build_messages(clean_question, sources)
        try:
            answer = self.llm.generate(messages)
        except LLMUnavailableError as exc:
            raise AskServiceError(str(exc), 500) from exc
        except Exception as exc:
            raise AskServiceError(LLM_ERROR_MESSAGE, 500) from exc
        if not isinstance(answer, str) or not answer.strip():
            raise AskServiceError(LLM_ERROR_MESSAGE, 500)
        clean_answer = answer.strip()
        # Если модель сказала «нет информации» (даже с точкой или пробелами), источники не показываем.
        if _is_no_info_answer(clean_answer):
            return AskResult(answer=NO_INFO_MESSAGE, sources=[])
        return AskResult(answer=clean_answer, sources=sources)
