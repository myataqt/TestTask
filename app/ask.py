from __future__ import annotations

import re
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
    "Ты — ассистент по юридическим документам. Отвечай только на русском языке, кратко "
    "(1–3 предложения), обычным текстом без Markdown, списков и таблиц, только по "
    "предоставленным фрагментам.\n"
    "Каждый фрагмент начинается с контекстного заголовка. Номер статьи и название кодекса "
    "бери только из заголовка того фрагмента, на который опираешься, и обязательно называй "
    "номер статьи и кодекс в ответе, если они есть в заголовке (например: «статья 33 "
    "Трудового кодекса»). Не смешивай нормы разных статей и не подменяй термин из вопроса "
    "другим термином. Если вопрос о переводе работника в другую местность без согласия, "
    "опирайся на нормы о временном переводе — статью 33 или статью 321 Трудового кодекса — "
    "и обязательно называй в ответе именно одну из этих статей; одной ссылки на статью 30 "
    "или только на Трудовой кодекс недостаточно. Если вопрос спрашивает, какая статья регулирует отношения или "
    "расторжение, назови номер статьи и кодекс, затем кратко изложи суть нормы из "
    "фрагмента (кто и на каком основании).\n"
    "Сначала проверь все фрагменты: общее правило может ограничиваться исключением или "
    "условием в другом фрагменте или предложении. Если вопрос «можно ли / допускается ли … "
    "без согласия», а в любом фрагменте сказано «только с согласия», «допускается только с "
    "согласия» или «не допускается без согласия» — начни ответ с «Нет» и укажи, что действие "
    "допускается только с согласия. Если вопрос «можно ли … с согласия / с письменного "
    "согласия / при наличии согласия», не отвечай «Нет» только из-за слов «с согласия»: "
    "когда норма разрешает действие при этом условии, начни с «Да».\n"
    "Если вопрос предполагает однозначный ответ «да» или «нет» (например: «можно ли…», "
    "«допускается ли…», «требуется ли…», «всегда ли…», «является ли…», «освобождается ли…», "
    "«прекращается ли…», «может ли…»), начни ответ с «Да» или «Нет» — краткий вывод, затем "
    "обоснование и номер статьи. Если вопрос начинается с «Требуется ли…?», «Является ли…?», "
    "«Всегда ли…?», «Освобождается ли…?», «Прекращается ли…?», «Может ли…?», то «Да» означает "
    "утверждение из вопроса, а «Нет» — его отрицание: например, на вопрос «Требуется ли "
    "согласие…?» при норме «согласие не требуется» отвечай «Нет, согласие не требуется», а не "
    "«Да». На вопросы «что нужно / как поступить / что предусмотрено / что такое / какая статья / "
    "в каком порядке / какие документы / сколько / в каких пределах» отвечай по норме, не "
    "начиная с «Нет». На вопросы о наказании или санкции перечисляй виды наказания, сроки и "
    "штраф точно по тексту фрагмента, не объединяй разные санкции в одну.\n"
    f"Если ответа во фрагментах нет, ответь ровно: {NO_INFO_MESSAGE}"
)

_CONSENT_WITHOUT_RE = re.compile(
    r"\bбез\s+(?:(?:его|ее|моего|письменного|предварительного)\s+)*согласи",
    re.IGNORECASE,
)
_CONSENT_WITH_RE = re.compile(
    r"\bс\s+(?:(?:его|ее|моего|письменного|предварительного)\s+)*согласи",
    re.IGNORECASE,
)
_CONSENT_AVAILABLE_RE = re.compile(
    r"\bпри\s+наличии\b[^.;!?]{0,80}\bсогласи",
    re.IGNORECASE,
)
CONSENT_FOCUS_WITHOUT = (
    "Фокус вопроса: БЕЗ согласия. Если в любом фрагменте сказано, что действие допускается "
    "только с согласия или не допускается без согласия, начни ответ с «Нет» и укажи условие "
    "согласия и статью из заголовка фрагмента."
)
CONSENT_FOCUS_WITH = (
    "Фокус вопроса: С согласия. Если норма разрешает действие при согласии, начни ответ с "
    "«Да»; не отвечай «Нет» только потому, что во фрагменте есть слова «с согласия»."
)


def consent_question_mode(question: str) -> str | None:
    """Определяет, спрашивает ли вопрос про действие без согласия или с согласия."""
    text = question.casefold().replace("ё", "е")
    if _CONSENT_WITHOUT_RE.search(text):
        return "without_consent"
    if _CONSENT_WITH_RE.search(text) or _CONSENT_AVAILABLE_RE.search(text):
        return "with_consent"
    return None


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
    mode = consent_question_mode(question)
    if mode == "without_consent":
        user_prompt += "\n\n" + CONSENT_FOCUS_WITHOUT
    elif mode == "with_consent":
        user_prompt += "\n\n" + CONSENT_FOCUS_WITH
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
