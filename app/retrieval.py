from __future__ import annotations

import numpy as np

from app.config import DEFAULT_RERANKER_MIN_SCORE
from app.storage import Storage, StoredChunk


class Retriever:
    """Двухэтапный поиск: быстрый отбор по косинусной близости, затем точная пересортировка reranker'ом."""

    def __init__(
        self,
        storage: Storage,
        embedder,
        reranker,
        *,
        candidate_k: int = 32,
        source_n: int = 6,
        min_score: float = DEFAULT_RERANKER_MIN_SCORE,
    ) -> None:
        # Проверяем настройки сразу, чтобы не получить странное поведение при поиске.
        if candidate_k <= 0:
            raise ValueError("candidate_k должен быть положительным")
        if source_n <= 0:
            raise ValueError("source_n должен быть положительным")
        if source_n > candidate_k:
            raise ValueError("source_n не может превышать candidate_k")
        if not (0.0 <= min_score <= 1.0):
            raise ValueError("min_score должен быть в диапазоне от 0 до 1")
        self.storage = storage
        self.embedder = embedder
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.source_n = source_n
        # Reranker возвращает вероятность 0..1, поэтому и порог задаём в этих же пределах.
        self.min_score = float(min_score)

    def has_chunks(self) -> bool:
        # Пригодится сервису вопросов, чтобы выбрать текст ошибки:
        # «нет документов» или «в документах нет подходящей информации».
        return self.storage.count_chunks() > 0

    def retrieve(self, query: str) -> list[StoredChunk]:
        # Корпус локальный и небольшой, поэтому на каждый вопрос читаем все фрагменты
        # и считаем похожесть одним матричным умножением — так проще и быстрее, чем отдельная векторная БД.
        chunks = self.storage.get_all_chunks()
        if not chunks:
            return []

        query_vector = np.asarray(self.embedder.embed_query(query), dtype=np.float64)
        if query_vector.ndim != 1 or query_vector.size == 0:
            raise ValueError("Модель вернула некорректный вектор запроса")
        matrix = np.asarray([chunk.embedding for chunk in chunks], dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != query_vector.shape[0]:
            raise ValueError("Размерность вектора запроса не совпадает с векторами фрагментов")

        # Косинусная близость: скалярное произведение, делённое на произведение длин векторов.
        dots = matrix @ query_vector
        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
        with np.errstate(divide="ignore", invalid="ignore"):
            similarities = np.where(norms > 0, dots / norms, 0.0)

        # Сортируем по убыванию близости; при равенстве — по номеру документа и фрагмента,
        # чтобы результат был предсказуемым.
        order = sorted(
            range(len(chunks)),
            key=lambda index: (
                -float(similarities[index]),
                chunks[index].document_id,
                chunks[index].ordinal,
            ),
        )
        candidates = [chunks[index] for index in order[: self.candidate_k]]

        # Reranker читает вопрос и фрагмент вместе и точнее оценивает, действительно ли фрагмент отвечает на вопрос.
        passages = [candidate.text for candidate in candidates]
        rerank_scores = list(self.reranker.score(query, passages))
        if len(rerank_scores) != len(candidates):
            raise ValueError("Reranker вернул неверное число оценок")
        ranked = sorted(
            enumerate(candidates),
            key=lambda item: (-float(rerank_scores[item[0]]), item[0]),
        )
        # Оставляем только достаточно уверенные фрагменты. Если таких нет, вернётся пустой список,
        # и приложение честно ответит, что информации нет.
        selected = [
            chunk
            for index, chunk in ranked
            if float(rerank_scores[index]) >= self.min_score
        ]
        return selected[: self.source_n]
