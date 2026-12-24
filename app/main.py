from __future__ import annotations

import html
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.ask import AskService, AskServiceError
from app.config import Settings
from app.documents import DocumentService, DocumentServiceError
from app.local_models import LocalE5Embedder, LocalLlamaLLM, LocalReranker
from app.retrieval import Retriever
from app.storage import Storage, StoredDocument

# Папка со статикой (index.html, app.js, style.css) лежит рядом с main.py.
STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    # Тело JSON-запроса к /api/ask. Пустая строка по умолчанию, чтобы проверка была в AskService.
    question: str = ""


def document_to_dict(document: StoredDocument) -> dict:
    # Единый формат ответа API для документа (без внутренних объектов базы).
    return {
        "id": document.id,
        "filename": document.filename,
        "size_bytes": document.size_bytes,
        "uploaded_at": document.uploaded_at,
        "sha256": document.sha256,
        "chunk_count": document.chunk_count,
        "index_version": document.index_version,
        "needs_reindex": document.needs_reindex,
    }


def sources_to_payload(sources) -> list[dict]:
    # В базе ordinal с нуля, но наружу (в API и интерфейс) отдаём нумерацию с единицы.
    return [
        {
            "document_id": chunk.document_id,
            "filename": chunk.filename,
            "ordinal": chunk.ordinal + 1,
            "text": chunk.text,
        }
        for chunk in sources
    ]


def render_document_page(document: StoredDocument, chunks: list) -> str:
    name = html.escape(document.filename)
    fragments = []
    for chunk in chunks:
        # id="fragment-N" — якорь для ссылок из блока «Источники»; CSS подсвечивает элемент :target.
        fragments.append(
            f'<section class="fragment" id="fragment-{chunk.ordinal + 1}">'
            f"<h2>Фрагмент №{chunk.ordinal + 1}</h2>"
            f"<p>{html.escape(chunk.text)}</p>"
            "</section>"
        )
    body = "\n".join(fragments)
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>{name} — документ</title>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="/static/style.css">
</head>
<body>
<main class="page">
<div class="top"><a href="/">← К документам</a><a class="download" href="/api/documents/{document.id}/file">Скачать оригинал .docx</a></div>
<h1>{name}</h1>
{body}
</main>
</body>
</html>
"""


def create_app(*, settings: Settings | None = None) -> FastAPI:
    # settings можно передать явно (удобно для тестов), иначе читаем настройки из окружения.
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        # Всё тяжёлое (база, модели, llama-server) поднимаем один раз при старте приложения,
        # а не на каждый запрос. Сервисы кладём в application.state, чтобы маршруты брали их оттуда.
        app_settings = settings or Settings.from_env()
        app_storage = Storage(app_settings.db_path)
        legacy_documents = [
            document.filename
            for document in app_storage.list_documents()
            if document.needs_reindex
        ]
        if legacy_documents:
            logger.warning(
                "Документы загружены прежней версией индекса и требуют повторной "
                "загрузки .docx: %s",
                ", ".join(legacy_documents),
            )
        app_embedder = LocalE5Embedder(app_settings.embedding_model)
        app_reranker = LocalReranker(app_settings.reranker_model)
        app_llm = LocalLlamaLLM(
            app_settings.llm_model_path,
            app_settings.models_dir / "llama.cpp",
            gpu_layers=app_settings.llm_gpu_layers,
        )
        retriever = Retriever(
            app_storage,
            app_embedder,
            app_reranker,
            candidate_k=app_settings.candidate_k,
            source_n=app_settings.source_n,
            min_score=app_settings.reranker_min_score,
        )
        application.state.settings = app_settings
        application.state.storage = app_storage
        application.state.document_service = DocumentService(
            app_storage, app_embedder, app_settings
        )
        application.state.ask_service = AskService(
            retriever, app_llm, max_question_chars=app_settings.max_question_chars
        )
        try:
            yield
        finally:
            # При остановке сервера обязательно гасим llama-server, чтобы не остался висеть процесс.
            app_llm.close()

    application = FastAPI(title="testTask", lifespan=lifespan)
    application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # Ошибки сервисов и валидации отдаём в едином формате {"detail": "..."} с русским текстом.
    @application.exception_handler(DocumentServiceError)
    async def handle_document_error(
        request: Request, exc: DocumentServiceError
    ) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @application.exception_handler(AskServiceError)
    async def handle_ask_error(request: Request, exc: AskServiceError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # FastAPI по умолчанию отвечает техническим текстом — заменяем его на понятный пользователю.
        fields = {
            str(part)
            for error in exc.errors()
            for part in error.get("loc", ())
        }
        if "question" in fields:
            detail = "Некорректный запрос: проверьте вопрос."
        else:
            detail = "Некорректный запрос: проверьте переданные данные."
        return JSONResponse(status_code=422, content={"detail": detail})

    @application.get("/", include_in_schema=False)
    def index() -> FileResponse:
        # Главная страница — обычный статический index.html, данные подгружает app.js.
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/documents/{document_id}", include_in_schema=False)
    def document_page(document_id: int, request: Request) -> HTMLResponse:
        storage: Storage = request.app.state.storage
        settings: Settings = request.app.state.settings
        document = storage.get_document(document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Документ не найден")
        # Если запись в базе есть, а файла на диске нет — это тоже 404, а не 500.
        if not (settings.uploads_dir / f"{document.id}.docx").is_file():
            raise HTTPException(status_code=404, detail="Файл документа не найден")
        return HTMLResponse(render_document_page(document, storage.get_chunks(document_id)))

    @application.get("/api/documents/{document_id}/file")
    def download_document(document_id: int, request: Request) -> FileResponse:
        storage: Storage = request.app.state.storage
        settings: Settings = request.app.state.settings
        document = storage.get_document(document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Документ не найден")
        path = settings.uploads_dir / f"{document.id}.docx"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Файл документа не найден")
        # Отдаём исходный файл с тем же именем, что было при загрузке.
        return FileResponse(
            path,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            filename=document.filename,
        )

    # --- JSON API для интерфейса и программного доступа ---

    @application.get("/api/documents")
    def list_documents(request: Request) -> list[dict]:
        service: DocumentService = request.app.state.document_service
        return [document_to_dict(doc) for doc in service.list_documents()]

    @application.post("/api/documents", status_code=201)
    async def upload_document(
        request: Request, file: Annotated[UploadFile, File()]
    ) -> dict:
        app_settings: Settings = request.app.state.settings
        service: DocumentService = request.app.state.document_service
        data = await file.read(app_settings.max_upload_bytes + 1)
        # Индексацию выполняем в отдельном потоке, чтобы не блокировать сервер.
        document = await run_in_threadpool(
            service.upload_document, file.filename, data
        )
        return document_to_dict(document)

    @application.delete("/api/documents/{document_id}")
    def delete_document(request: Request, document_id: int) -> dict:
        service: DocumentService = request.app.state.document_service
        if not service.delete_document(document_id):
            raise HTTPException(status_code=404, detail="Документ не найден")
        return {"status": "deleted", "id": document_id}

    @application.post("/api/ask")
    def ask(request: Request, payload: AskRequest) -> dict:
        # Обычная синхронная функция: FastAPI сам выполнит её в пуле потоков.
        service: AskService = request.app.state.ask_service
        result = service.ask(payload.question)
        return {
            "answer": result.answer,
            "sources": sources_to_payload(result.sources),
        }

    return application


# Объект приложения для команды `uvicorn app.main:app`.
app = create_app()
