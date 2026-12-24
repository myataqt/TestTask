from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.storage import CURRENT_INDEX_VERSION, Storage
from tests.conftest import make_docx

ROOT = Path(__file__).resolve().parents[1]

LEGACY_SCHEMA = """
CREATE TABLE documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL,
    uploaded_at TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    chunk_count INTEGER NOT NULL
);
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL,
    UNIQUE(document_id, ordinal)
);
"""


def _create_legacy_db(path: Path, filename: str = "old.docx") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.executescript(LEGACY_SCHEMA)
        connection.execute(
            """
            INSERT INTO documents (filename, size_bytes, uploaded_at, sha256, chunk_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (filename, 10, "2026-01-01T00:00:00+00:00", "abc", 0),
        )
        connection.commit()
    finally:
        connection.close()


def test_storage_migrates_legacy_database_and_marks_old_documents(tmp_path):
    db_path = tmp_path / "rag.db"
    _create_legacy_db(db_path)

    storage = Storage(db_path)

    documents = storage.list_documents()
    assert len(documents) == 1
    assert documents[0].index_version == 0
    assert documents[0].needs_reindex is True
    assert CURRENT_INDEX_VERSION >= 2


def test_get_all_chunks_skips_legacy_documents(tmp_path):
    storage = Storage(tmp_path / "rag.db")
    storage.save_document(
        filename="old.docx",
        size_bytes=1,
        uploaded_at="2026-01-01T00:00:00+00:00",
        sha256="old",
        chunks=["Старый фрагмент без контекста"],
        embeddings=[[1.0, 0.0]],
        index_version=0,
    )
    storage.save_document(
        filename="new.docx",
        size_bytes=1,
        uploaded_at="2026-01-02T00:00:00+00:00",
        sha256="new",
        chunks=["Документ: «Новый кодекс». Статья 1. Норма\nТекст"],
        embeddings=[[1.0, 0.0]],
    )

    chunks = storage.get_all_chunks()

    assert [chunk.text for chunk in chunks] == [
        "Документ: «Новый кодекс». Статья 1. Норма\nТекст"
    ]


def test_count_chunks_ignores_legacy_documents(tmp_path):
    storage = Storage(tmp_path / "rag.db")
    storage.save_document(
        filename="old.docx",
        size_bytes=1,
        uploaded_at="2026-01-01T00:00:00+00:00",
        sha256="old",
        chunks=["Старый фрагмент без контекста"],
        embeddings=[[1.0, 0.0]],
        index_version=0,
    )

    assert storage.count_chunks() == 0
    assert storage.get_all_chunks() == []

    storage.save_document(
        filename="new.docx",
        size_bytes=1,
        uploaded_at="2026-01-02T00:00:00+00:00",
        sha256="new",
        chunks=["Документ: «Новый кодекс». Статья 1. Норма\nТекст"],
        embeddings=[[1.0, 0.0]],
    )

    assert storage.count_chunks() == 1


class _FakeEmbedder:
    def __init__(self, model_name):
        pass

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


class _FakeReranker:
    def __init__(self, model_name):
        pass


class _FakeLLM:
    def __init__(self, *args, **kwargs):
        pass

    def close(self):
        pass


def test_api_reports_legacy_documents_and_clears_flag_after_reupload(
    tmp_path, monkeypatch, caplog
):
    import logging

    import app.main as main

    monkeypatch.setattr(main, "LocalE5Embedder", _FakeEmbedder)
    monkeypatch.setattr(main, "LocalReranker", _FakeReranker)
    monkeypatch.setattr(main, "LocalLlamaLLM", _FakeLLM)
    settings = Settings(data_dir=tmp_path / "data", models_dir=tmp_path / "models")
    _create_legacy_db(settings.db_path, filename="old.docx")

    with caplog.at_level(logging.WARNING, logger="app.main"):
        with TestClient(main.create_app(settings=settings)) as client:
            assert "old.docx" in caplog.text
            assert "требуют" in caplog.text or "старой" in caplog.text
            before = client.get("/api/documents").json()
            assert len(before) == 1
            assert before[0]["index_version"] == 0
            assert before[0]["needs_reindex"] is True

            upload = client.post(
                "/api/documents",
                files={
                    "file": (
                        "old.docx",
                        make_docx(["Документ", "Статья 1. Норма", "Текст нормы."]),
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                },
            )
            assert upload.status_code == 201
            after = client.get("/api/documents").json()
            assert len(after) == 1
            assert after[0]["index_version"] == CURRENT_INDEX_VERSION
            assert after[0]["needs_reindex"] is False


def test_ui_has_reindex_warning_banner_for_legacy_documents():
    html = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")

    assert 'id="reindex-warning"' in html
    assert "Загрузите" in html
    assert "needs_reindex" in script
