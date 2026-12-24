from __future__ import annotations

import sqlite3
from array import array
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

# Две таблицы: сами документы и их фрагменты с векторами.
# ordinal — внутренний номер фрагмента с нуля; пользователю показываем ordinal + 1.
# ON DELETE CASCADE удаляет фрагменты вместе с документом.
# Имя файла уникально, поэтому повторная загрузка того же файла заменяет старую версию.
# index_version=0 означает, что документ загружен прежней версией чанкера и требует перезагрузки.
CURRENT_INDEX_VERSION = 2
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL,
    uploaded_at TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    index_version INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL,
    UNIQUE(document_id, ordinal)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
"""


@dataclass(frozen=True)
class StoredDocument:
    id: int
    filename: str
    size_bytes: int
    uploaded_at: str
    sha256: str
    chunk_count: int
    index_version: int = 0

    @property
    def needs_reindex(self) -> bool:
        return self.index_version < CURRENT_INDEX_VERSION


@dataclass(frozen=True)
class StoredChunk:
    id: int
    document_id: int
    filename: str
    ordinal: int
    text: str
    embedding: list[float]


def _pack_vector(values: Sequence[float]) -> bytes:
    # SQLite не умеет хранить список чисел, поэтому пакуем вектор во float32-байты (BLOB).
    return array("f", (float(v) for v in values)).tobytes()


def _unpack_vector(blob: bytes) -> list[float]:
    values = array("f")
    values.frombytes(blob)
    return [float(v) for v in values]


class Storage:

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.executescript(SCHEMA)
            # Миграция старой базы: добавляем столбец версии индекса без потери данных.
            columns = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "index_version" not in columns:
                conn.execute(
                    "ALTER TABLE documents ADD COLUMN index_version INTEGER NOT NULL DEFAULT 0"
                )
            conn.commit()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        # Открываем отдельное соединение на операцию — так проще и безопаснее при работе из потоков.
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        # Внешние ключи в SQLite выключены по умолчанию, включаем для каскадного удаления.
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> StoredDocument:
        return StoredDocument(
            id=int(row["id"]),
            filename=str(row["filename"]),
            size_bytes=int(row["size_bytes"]),
            uploaded_at=str(row["uploaded_at"]),
            sha256=str(row["sha256"]),
            chunk_count=int(row["chunk_count"]),
            index_version=int(row["index_version"]),
        )

    def save_document(
        self,
        *,
        filename: str,
        size_bytes: int,
        uploaded_at: str,
        sha256: str,
        chunks: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        on_before_commit: Callable[[StoredDocument], None] | None = None,
        index_version: int = CURRENT_INDEX_VERSION,
    ) -> StoredDocument:
        if not filename:
            raise ValueError("Имя файла не может быть пустым")
        if not chunks:
            raise ValueError("Документ должен содержать хотя бы один фрагмент")
        if len(chunks) != len(embeddings):
            raise ValueError("Число фрагментов и векторов должно совпадать")

        # Пакуем все векторы заранее, чтобы не делать лишнюю работу внутри транзакции.
        packed_vectors = [_pack_vector(vector) for vector in embeddings]
        # Второй контекст (conn) — это транзакция: commit при успехе или rollback при исключении.
        with self._connection() as conn, conn:
            existing = conn.execute(
                "SELECT id FROM documents WHERE filename = ?", (filename,)
            ).fetchone()
            if existing is not None:
                # Файл с тем же именем загружен повторно — заменяем старую запись.
                # Фрагменты удалятся сами благодаря ON DELETE CASCADE.
                conn.execute("DELETE FROM documents WHERE id = ?", (existing["id"],))
            cursor = conn.execute(
                """
                INSERT INTO documents (filename, size_bytes, uploaded_at, sha256, chunk_count, index_version)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (filename, size_bytes, uploaded_at, sha256, len(chunks), int(index_version)),
            )
            document_id = int(cursor.lastrowid)
            conn.executemany(
                """
                INSERT INTO chunks (document_id, ordinal, text, embedding)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (document_id, ordinal, str(text), packed_vectors[ordinal])
                    for ordinal, text in enumerate(chunks)
                ],
            )
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            document = self._row_to_document(row)
            if on_before_commit is not None:
                # Колбэк вызывается до commit: если перенос файла не удался,
                # транзакция откатится и в базе не останется «полузагруженного» документа.
                on_before_commit(document)
            return document

    def list_documents(self) -> list[StoredDocument]:
        with self._connection() as conn:
            # Сначала показываем недавно загруженные документы.
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY uploaded_at DESC, id DESC"
            ).fetchall()
        return [self._row_to_document(row) for row in rows]

    def get_document(self, document_id: int) -> StoredDocument | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return self._row_to_document(row) if row is not None else None

    def get_document_by_filename(self, filename: str) -> StoredDocument | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE filename = ?", (filename,)
            ).fetchone()
        return self._row_to_document(row) if row is not None else None

    def delete_document(self, document_id: int) -> bool:
        with self._connection() as conn, conn:
            cursor = conn.execute(
                "DELETE FROM documents WHERE id = ?", (document_id,)
            )
            return cursor.rowcount > 0

    def get_chunks(self, document_id: int) -> list[StoredChunk]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.document_id, d.filename, c.ordinal, c.text, c.embedding
                FROM chunks AS c
                JOIN documents AS d ON d.id = c.document_id
                WHERE c.document_id = ?
                ORDER BY c.ordinal ASC
                """,
                (document_id,),
            ).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def get_all_chunks(self) -> list[StoredChunk]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.document_id, d.filename, c.ordinal, c.text, c.embedding
                FROM chunks AS c
                JOIN documents AS d ON d.id = c.document_id
                WHERE d.index_version >= ?
                ORDER BY c.document_id ASC, c.ordinal ASC
                """,
                (CURRENT_INDEX_VERSION,),
            ).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def count_chunks(self) -> int:
        # Считаем только актуальные фрагменты, чтобы отличить «документов нет вообще»
        # от «документы есть, но ничего не подошло» с учётом версии индекса.
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS total
                FROM chunks AS c
                JOIN documents AS d ON d.id = c.document_id
                WHERE d.index_version >= ?
                """,
                (CURRENT_INDEX_VERSION,),
            ).fetchone()
        return int(row["total"])

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> StoredChunk:
        return StoredChunk(
            id=int(row["id"]),
            document_id=int(row["document_id"]),
            filename=str(row["filename"]),
            ordinal=int(row["ordinal"]),
            text=str(row["text"]),
            embedding=_unpack_vector(row["embedding"]),
        )
