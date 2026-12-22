from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from app.chunking import DocumentExtractionError, chunk_text, extract_docx_text
from app.config import Settings
from app.storage import Storage, StoredDocument

logger = logging.getLogger(__name__)


class DocumentServiceError(Exception):
    """Базовая ошибка сервиса документов: текст и HTTP-код показываются клиенту."""
    status_code = 400

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class DocumentValidationError(DocumentServiceError):
    # Ошибка в данных от пользователя: не тот формат, пустой файл и т.п
    status_code = 400


class DocumentTooLargeError(DocumentServiceError):
    # Слишком большой файл
    status_code = 413


class DocumentIndexingError(DocumentServiceError):
    # Внутренняя ошибка (сохранение, векторизация) — подробности не светим пользователю
    status_code = 500


class _OriginalCommitError(Exception):
    # Служебная ошибка колбэка: отличает сбой переноса файла от сбоя базы,
    # чтобы вернуть пользователю правильное сообщение.
    pass


def sanitize_filename(filename: str | None) -> str:
    # Оставляем только само имя файла: путь вроде ..\..\evil.docx не должен попасть на диск
    if not filename or not filename.strip():
        raise DocumentValidationError("Не указано имя файла.")
    name = filename.replace("\\", "/").split("/")[-1].strip()
    if not name or name in {".", ".."}:
        raise DocumentValidationError("Некорректное имя файла.")
    return name


class DocumentService:
    """Загрузка, проверка, индексация и удаление документов."""

    def __init__(self, storage: Storage, embedder, settings: Settings):
        self.storage = storage
        self.embedder = embedder
        self.settings = settings
        # Загрузки и удаления меняют и базу, и файлы на диске, поэтому выполняем их по очереди.
        # RLock (а не Lock) нужен, чтобы один и тот же поток мог войти в блокировку повторно.
        self._lock = threading.RLock()

    def list_documents(self) -> list[StoredDocument]:
        return self.storage.list_documents()

    def _validate_embeddings(self, embeddings: list[list[float]], expected: int) -> None:
        # Защищаемся от «битой» модели: пустые векторы, NaN/бесконечности,
        # разная длина или неверное количество векторов сломали бы поиск позже.
        if len(embeddings) != expected:
            raise DocumentIndexingError(
                "Не удалось вычислить векторы документа. Попробуйте ещё раз."
            )
        dimensions = set()
        for vector in embeddings:
            if not vector:
                raise DocumentIndexingError(
                    "Не удалось вычислить векторы документа. Попробуйте ещё раз."
                )
            if not all(math.isfinite(float(value)) for value in vector):
                raise DocumentIndexingError(
                    "Не удалось вычислить векторы документа. Попробуйте ещё раз."
                )
            dimensions.add(len(vector))
        if len(dimensions) != 1:
            raise DocumentIndexingError(
                "Не удалось вычислить векторы документа. Попробуйте ещё раз."
            )

    def upload_document(self, filename: str | None, data: bytes) -> StoredDocument:
        with self._lock:
            return self._upload_document_impl(filename, data)

    def _upload_document_impl(
        self, filename: str | None, data: bytes
    ) -> StoredDocument:
        # 1. Проверки: имя, расширение, размер и непустое содержимое.
        name = sanitize_filename(filename)
        if not name.lower().endswith(".docx"):
            raise DocumentValidationError("Поддерживаются только файлы .docx")
        if len(data) > self.settings.max_upload_bytes:
            limit_mb = self.settings.max_upload_bytes / (1024 * 1024)
            limit_text = f"{limit_mb:g}"
            raise DocumentTooLargeError(f"Файл слишком большой: максимум {limit_text} МБ.")
        if not data:
            raise DocumentValidationError("Файл пустой.")

        # 2. Достаём текст и режем его на фрагменты.
        try:
            extracted = extract_docx_text(data)
        except DocumentExtractionError as exc:
            raise DocumentValidationError(str(exc)) from exc

        chunks = chunk_text(
            extracted,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise DocumentValidationError("Не удалось извлечь текст из документа .docx.")

        # 3. Считаем векторы всех фрагментов (модель e5 работает на CPU).
        try:
            embeddings = self.embedder.embed_documents(chunks)
        except Exception as exc:
            raise DocumentIndexingError(
                "Не удалось вычислить векторы документа. Попробуйте ещё раз."
            ) from exc
        self._validate_embeddings(embeddings, len(chunks))

        # 4. Готовим данные для сохранения. Оригинал кладём во временный файл:
        # так он не попадёт в uploads под финальным именем, пока база не сохранилась.
        old_document = self.storage.get_document_by_filename(name)
        sha256 = hashlib.sha256(data).hexdigest()
        uploaded_at = datetime.now(UTC).isoformat(timespec="seconds")
        uploads_dir = self.settings.uploads_dir
        uploads_dir.mkdir(parents=True, exist_ok=True)
        temp_path = uploads_dir / f".tmp-{uuid.uuid4().hex}.docx"
        final_path: Path | None = None

        def move_original_before_commit(document: StoredDocument) -> None:
            # Вызывается из storage.save_document внутри транзакции, прямо перед commit.
            # Если перенос не удался — бросаем _OriginalCommitError, и база откатит изменения.
            nonlocal final_path
            destination = uploads_dir / f"{document.id}.docx"
            try:
                os.replace(temp_path, destination)
            except OSError as exc:
                raise _OriginalCommitError from exc
            final_path = destination

        try:
            try:
                temp_path.write_bytes(data)
            except OSError as exc:
                raise DocumentIndexingError(
                    "Не удалось сохранить оригинал документа."
                ) from exc

            try:
                # 5. База и оригинал сохраняются согласованно: либо оба, либо ничего.
                document = self.storage.save_document(
                    filename=name,
                    size_bytes=len(data),
                    uploaded_at=uploaded_at,
                    sha256=sha256,
                    chunks=chunks,
                    embeddings=embeddings,
                    on_before_commit=move_original_before_commit,
                )
            except _OriginalCommitError as exc:
                raise DocumentIndexingError(
                    "Не удалось сохранить оригинал документа."
                ) from exc
            except Exception as exc:
                # Транзакция уже откатилась, но файл мог успеть переехать на финальное место — убираем его.
                if final_path is not None and final_path.exists():
                    try:
                        final_path.unlink()
                    except OSError:
                        logger.warning(
                            "Не удалось удалить новый оригинал документа %s",
                            final_path.name,
                        )
                raise DocumentIndexingError(
                    "Не удалось сохранить документ. Попробуйте ещё раз."
                ) from exc

            # 6. Если документ с тем же именем заменён, удаляем его старый оригинал.
            if old_document is not None:
                old_path = uploads_dir / f"{old_document.id}.docx"
                if old_path != final_path and old_path.exists():
                    try:
                        old_path.unlink()
                    except OSError:
                        logger.warning(
                            "Не удалось удалить старый оригинал документа %s",
                            old_path.name,
                        )
            return document
        finally:
            # Временный файл в любом случае не должен оставаться в uploads.
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    logger.warning(
                        "Не удалось удалить временный файл %s", temp_path.name
                    )

    def delete_document(self, document_id: int) -> bool:
        with self._lock:
            return self._delete_document_impl(document_id)

    def _delete_document_impl(self, document_id: int) -> bool:
        document = self.storage.get_document(document_id)
        if document is None:
            return False
        deleted = self.storage.delete_document(document_id)
        if not deleted:
            return False
        # Сначала удаляем запись из базы (фрагменты уйдут каскадом), потом оригинал с диска.
        # Ошибка удаления файла не должна ломать ответ: документ в базе уже удалён.
        original_path = self.settings.uploads_dir / f"{document.id}.docx"
        try:
            original_path.unlink(missing_ok=True)
        except OSError:
            logger.warning(
                "Не удалось удалить оригинал документа %s", original_path.name
            )
        return True
