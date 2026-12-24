from __future__ import annotations

import pytest

from app.chunking import DocumentExtractionError
from app.config import Settings
from app.documents import DocumentService, DocumentValidationError
from app.storage import Storage
from tests.conftest import KOBS, demo_bytes, make_docx, split_chunk


class FakeEmbedder:
    def __init__(self):
        self.document_calls: list[list[str]] = []

    def embed_documents(self, texts):
        texts = list(texts)
        self.document_calls.append(texts)
        return [[1.0, float(index + 1)] for index, _ in enumerate(texts)]

    def embed_query(self, text: str):
        return [1.0, 0.0]


def make_service(tmp_path):
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    storage = Storage(settings.db_path)
    embedder = FakeEmbedder()
    return DocumentService(storage, embedder, settings), storage, embedder, settings


def test_upload_indexes_contextual_chunks_and_embeds_their_full_text(tmp_path):
    service, storage, embedder, settings = make_service(tmp_path)
    data = demo_bytes(KOBS)

    document = service.upload_document(KOBS, data)

    chunks = storage.get_chunks(document.id)
    assert document.chunk_count == len(chunks) > 0
    assert len(embedder.document_calls) == 1
    embedded_texts = embedder.document_calls[0]
    assert embedded_texts == [chunk.text for chunk in chunks]

    headers_and_bodies = [split_chunk(chunk.text) for chunk in chunks]
    assert any(
        "Статья 190. Обязанности ребенка вне семьи" in header
        and "Ребенок обязан уважать историко-культурное наследие" in body
        for header, body in headers_and_bodies
    )
    assert all("СОДЕРЖАНИЕ" not in chunk.text for chunk in chunks)
    assert (settings.uploads_dir / f"{document.id}.docx").is_file()


def test_reupload_same_filename_replaces_old_chunks_and_file(tmp_path):
    service, storage, _, settings = make_service(tmp_path)
    first = make_docx(["Первый документ", "Статья 1. Старая", "Текст старой статьи."])
    second = make_docx(["Второй документ", "Статья 1. Новая", "Текст новой статьи."])

    old_document = service.upload_document("same.docx", first)
    old_path = settings.uploads_dir / f"{old_document.id}.docx"
    assert old_path.is_file()

    new_document = service.upload_document("same.docx", second)

    documents = storage.list_documents()
    assert len(documents) == 1
    assert documents[0].id == new_document.id != old_document.id
    chunks = storage.get_chunks(new_document.id)
    combined = " ".join(chunk.text for chunk in chunks)
    assert "Текст новой статьи." in combined
    assert "Текст старой статьи." not in combined
    assert "Статья 1. Новая" in combined
    assert not old_path.exists()
    assert (settings.uploads_dir / f"{new_document.id}.docx").is_file()


def test_delete_removes_document_chunks_and_original_file(tmp_path):
    service, storage, _, settings = make_service(tmp_path)
    data = make_docx(["Удаляемый документ", "Статья 1. Удаление", "Текст для удаления."])
    document = service.upload_document("delete.docx", data)
    original_path = settings.uploads_dir / f"{document.id}.docx"

    assert service.delete_document(document.id) is True

    assert storage.get_document(document.id) is None
    assert storage.get_chunks(document.id) == []
    assert storage.count_chunks() == 0
    assert not original_path.exists()
    assert service.delete_document(document.id) is False


def test_non_docx_file_is_rejected_with_user_friendly_error(tmp_path):
    service, storage, _, _ = make_service(tmp_path)

    with pytest.raises(DocumentValidationError) as exc_info:
        service.upload_document("notes.txt", b"plain text")

    assert "docx" in exc_info.value.message.lower()
    assert storage.list_documents() == []
