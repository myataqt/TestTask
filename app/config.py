from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Минимальная оценка reranker (0..1), чтобы фрагмент попал в ответ.
# Порог отключает явно нерелевантные куски: у вопросов не по теме оценка обычно ниже 0.02.
# Значение проверяется на бенчмарке, чтобы отсекать провокации и не терять обычные вопросы.
DEFAULT_RERANKER_MIN_SCORE = 0.05


# Настройки собраны в одном месте. frozen=True не даёт случайно поменять их во время работы.
@dataclass(frozen=True)
class Settings:

    data_dir: Path
    # Ограничения на загружаемый файл и вопрос
    max_upload_bytes: int = 20 * 1024 * 1024
    chunk_size: int = 800
    # Сколько кандидатов берём после поиска по векторам и сколько оставляем после reranker
    candidate_k: int = 32
    source_n: int = 6
    reranker_min_score: float = DEFAULT_RERANKER_MIN_SCORE
    # Локальные модели: имена по умолчанию, но пути обычно подставляются из models_dir
    embedding_model: str = "intfloat/multilingual-e5-small"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    llm_model_filename: str = "Qwen3.5-4B-Q4_K_M.gguf"
    llm_gpu_layers: int = 99
    models_dir: Path = Path("models")
    max_question_chars: int = 2000

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rag.db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def llm_model_path(self) -> Path:
        return self.models_dir / self.llm_model_filename

    @classmethod
    def from_env(cls) -> Settings:
        # Пути можно переопределить переменными окружения, иначе берём папки рядом с проектом.
        data_dir = Path(os.environ.get("RAG_DATA_DIR", "data"))
        models_dir = Path(os.environ.get("RAG_MODELS_DIR", "models"))
        embedding_model = os.environ.get("RAG_EMBEDDING_MODEL") or str(
            models_dir / "embedding"
        )
        reranker_model = os.environ.get("RAG_RERANKER_MODEL") or str(
            models_dir / "reranker"
        )
        # Количество слоёв LLM на GPU: проверяем сразу, чтобы ошибка в настройках была понятной.
        # 0 включает CPU-режим (llama-server получит -ngl 0).
        raw_gpu_layers = os.environ.get("RAG_LLM_GPU_LAYERS", "99")
        try:
            llm_gpu_layers = int(raw_gpu_layers)
        except ValueError as exc:
            raise ValueError(
                "Переменная RAG_LLM_GPU_LAYERS должна быть целым числом."
            ) from exc
        if llm_gpu_layers < 0:
            raise ValueError(
                "Переменная RAG_LLM_GPU_LAYERS должна быть неотрицательной "
                "(0 — режим CPU)."
            )

        def read_positive_int(name: str, default: int) -> int:
            raw = os.environ.get(name)
            if raw is None or not raw.strip():
                return default
            try:
                value = int(raw)
            except ValueError as exc:
                raise ValueError(
                    f"Переменная {name} должна быть целым числом."
                ) from exc
            if value <= 0:
                raise ValueError(
                    f"Переменная {name} должна быть положительным числом."
                )
            return value

        candidate_k = read_positive_int("RAG_CANDIDATE_K", cls.candidate_k)
        source_n = read_positive_int("RAG_SOURCE_N", cls.source_n)
        if source_n > candidate_k:
            raise ValueError(
                "Переменная RAG_SOURCE_N не может превышать RAG_CANDIDATE_K."
            )
        # Порог reranker: пустое значение или отсутствие переменной — используем значение по умолчанию.
        raw_min_score = os.environ.get("RAG_RERANKER_MIN_SCORE")
        if raw_min_score is None or not raw_min_score.strip():
            reranker_min_score = DEFAULT_RERANKER_MIN_SCORE
        else:
            try:
                reranker_min_score = float(raw_min_score)
            except ValueError as exc:
                raise ValueError(
                    "Переменная RAG_RERANKER_MIN_SCORE должна быть числом."
                ) from exc
            if not (0.0 <= reranker_min_score <= 1.0):
                raise ValueError(
                    "Переменная RAG_RERANKER_MIN_SCORE должна быть "
                    "в диапазоне от 0 до 1."
                )
        return cls(
            data_dir=data_dir,
            models_dir=models_dir,
            embedding_model=embedding_model,
            reranker_model=reranker_model,
            llm_gpu_layers=llm_gpu_layers,
            candidate_k=candidate_k,
            source_n=source_n,
            reranker_min_score=reranker_min_score,
        )
