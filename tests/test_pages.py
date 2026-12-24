from __future__ import annotations

from app.main import render_document_page, sources_to_payload
from app.storage import StoredChunk, StoredDocument

CONTEXT_1 = (
    "Документ: «Тестовый кодекс». Статья 1. Первая статья\n"
    "Первый текст с <спецсимволами> & проверкой."
)
CONTEXT_2 = (
    "Документ: «Тестовый кодекс». Статья 2. Вторая статья\n"
    "Второй текст."
)


def make_stored_chunk(ordinal: int, text: str) -> StoredChunk:
    return StoredChunk(
        id=ordinal + 1,
        document_id=7,
        filename="Тестовый кодекс.docx",
        ordinal=ordinal,
        text=text,
        embedding=[0.1, 0.2],
    )


def test_sources_payload_keeps_context_and_one_based_ordinal():
    payload = sources_to_payload(
        [make_stored_chunk(0, CONTEXT_1), make_stored_chunk(2, CONTEXT_2)]
    )

    assert [item["ordinal"] for item in payload] == [1, 3]
    assert payload[0]["text"] == CONTEXT_1
    assert "Статья 1. Первая статья" in payload[0]["text"]
    assert payload[1]["document_id"] == 7
    assert payload[1]["filename"] == "Тестовый кодекс.docx"


def test_document_page_renders_contextual_fragments_anchors_and_download_link():
    document = StoredDocument(
        id=7,
        filename="Тестовый кодекс.docx",
        size_bytes=123,
        uploaded_at="2026-12-24T00:00:00+00:00",
        sha256="abc",
        chunk_count=2,
    )
    html = render_document_page(
        document,
        [make_stored_chunk(0, CONTEXT_1), make_stored_chunk(1, CONTEXT_2)],
    )

    assert 'id="fragment-1"' in html
    assert 'id="fragment-2"' in html
    assert "Статья 1. Первая статья" in html
    assert "Статья 2. Вторая статья" in html
    assert "Первый текст с &lt;спецсимволами&gt; &amp; проверкой." in html
    assert "<спецсимволами>" not in html
    assert "/api/documents/7/file" in html
