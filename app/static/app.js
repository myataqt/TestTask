"use strict";

const DOCUMENTS_EMPTY_TEXT = "Документы ещё не загружены";

// Ссылки на элементы страницы ищем один раз при загрузке скрипта.
const elements = {
    uploadForm: document.getElementById("upload-form"),
    fileInput: document.getElementById("file-input"),
    fileName: document.getElementById("file-name"),
    uploadButton: document.getElementById("upload-button"),
    uploadStatus: document.getElementById("upload-status"),
    reindexWarning: document.getElementById("reindex-warning"),
    documentsEmpty: document.getElementById("documents-empty"),
    documentsList: document.getElementById("documents-list"),
    chat: document.getElementById("chat"),
    chatEmpty: document.getElementById("chat-empty"),
    askForm: document.getElementById("ask-form"),
    questionInput: document.getElementById("question-input"),
    askButton: document.getElementById("ask-button"),
    askStatus: document.getElementById("ask-status"),
    askError: document.getElementById("ask-error"),
};

// Флаги не дают запустить вторую загрузку или второй вопрос, пока идёт первый запрос.
let documents = [];
let isUploading = false;
let isAsking = false;

function showUploadStatus(message, kind) {
    elements.uploadStatus.hidden = false;
    elements.uploadStatus.className = `status ${kind}`;
    elements.uploadStatus.textContent = message;
}

function showAskError(message) {
    elements.askError.hidden = false;
    elements.askError.textContent = message;
}

function clearAskError() {
    elements.askError.hidden = true;
    elements.askError.textContent = "";
}

// Показывает имена выбранных файлов рядом с кнопкой выбора.
function updateFileName() {
    const files = elements.fileInput.files;
    const count = files ? files.length : 0;
    if (!count) {
        elements.fileName.textContent = "Файл не выбран";
        return;
    }
    if (count === 1) {
        elements.fileName.textContent = files[0].name;
        return;
    }
    const names = Array.from(files).map((file) => file.name).join(", ");
    elements.fileName.textContent = `Выбрано файлов: ${count}: ${names}`;
}

function showAskStatus() {
    elements.askStatus.hidden = false;
    elements.askStatus.className = "status loading";
    elements.askStatus.textContent = "Ищу ответ…";
}

function hideAskStatus() {
    elements.askStatus.hidden = true;
}

// Достаёт текст ошибки из JSON-ответа сервера, а если его нет — возвращает запасной.
async function extractError(response, fallback) {
    try {
        const data = await response.json();
        if (data && typeof data.detail === "string" && data.detail.trim()) {
            return data.detail;
        }
    } catch (error) {
        // Ответ не JSON — используем запасное сообщение.
    }
    return fallback;
}

// Перерисовывает список документов и создаёт кнопку удаления для каждого.
// Текст выводим через textContent, чтобы имя файла не могло сломать разметку.
function renderDocuments() {
    elements.documentsList.replaceChildren();
    elements.reindexWarning.hidden = !documents.some((doc) => doc.needs_reindex);
    if (!documents.length) {
        elements.documentsEmpty.textContent = DOCUMENTS_EMPTY_TEXT;
        elements.documentsEmpty.hidden = false;
        return;
    }
    elements.documentsEmpty.hidden = true;
    for (const doc of documents) {
        const item = document.createElement("li");
        item.className = "document-item";

        const name = document.createElement("span");
        name.className = "document-name";
        name.textContent = doc.filename;

        const deleteButton = document.createElement("button");
        deleteButton.type = "button";
        deleteButton.className = "delete-button";
        deleteButton.textContent = "Удалить";
        deleteButton.setAttribute("aria-label", `Удалить документ ${doc.filename}`);
        deleteButton.disabled = isUploading;
        deleteButton.addEventListener("click", () => {
            if (!isUploading) {
                deleteDocument(doc.id, deleteButton);
            }
        });

        item.append(name, deleteButton);
        elements.documentsList.append(item);
    }
}

// Загружает список документов с сервера при открытии страницы и после изменений.
async function loadDocuments() {
    try {
        const response = await fetch("/api/documents");
        if (!response.ok) {
            const message = await extractError(
                response,
                "Не удалось загрузить список документов.",
            );
            showUploadStatus(message, "error");
            return;
        }
        documents = await response.json();
        renderDocuments();
    } catch (error) {
        showUploadStatus(
            "Не удалось загрузить список документов. Проверьте соединение с сервером.",
            "error",
        );
    }
}

// Удаляет документ через API и обновляет список.
async function deleteDocument(documentId, button) {
    if (isUploading) {
        return;
    }
    button.disabled = true;
    try {
        const response = await fetch(`/api/documents/${documentId}`, { method: "DELETE" });
        if (!response.ok) {
            const message = await extractError(response, "Не удалось удалить документ.");
            showUploadStatus(message, "error");
            await loadDocuments();
            return;
        }
        await loadDocuments();
        showUploadStatus("Документ удалён.", "success");
    } catch (error) {
        button.disabled = false;
        showUploadStatus(
            "Не удалось удалить документ. Проверьте соединение с сервером.",
            "error",
        );
    }
}

// Сбрасывает блок ответа к пустому состоянию.
function clearAnswer() {
    elements.chat.replaceChildren(elements.chatEmpty);
    elements.chatEmpty.hidden = false;
}

// Показывает вопрос, ответ и источники.
// Если источников нет (в том числе при ответе «нет информации»), блок «Источники» не выводится.
function renderAnswer(question, answer, sources) {
    clearAnswer();
    elements.chatEmpty.hidden = true;

    const block = document.createElement("div");
    block.className = "answer";

    const asked = document.createElement("p");
    asked.className = "answer-question";
    asked.textContent = question;
    block.append(asked);

    const text = document.createElement("p");
    text.className = "answer-text";
    text.textContent = answer;
    block.append(text);

    if (Array.isArray(sources) && sources.length > 0) {
        const sourcesBlock = document.createElement("div");
        sourcesBlock.className = "sources";

        const title = document.createElement("h3");
        title.textContent = "Источники";

        const list = document.createElement("ul");
        list.className = "sources-list";
        for (const source of sources) {
            const item = document.createElement("li");
            item.className = "source-item";

            const sourceTitle = document.createElement("a");
            sourceTitle.className = "source-title";
            sourceTitle.href = `/documents/${source.document_id}#fragment-${source.ordinal}`;
            sourceTitle.target = "_blank";
            sourceTitle.rel = "noopener";
            sourceTitle.textContent = `${source.filename} — фрагмент №${source.ordinal}`;

            const sourceText = document.createElement("p");
            sourceText.className = "source-text";
            sourceText.textContent = source.text;

            item.append(sourceTitle, sourceText);
            list.append(item);
        }
        sourcesBlock.append(title, list);
        block.append(sourcesBlock);
    }

    elements.chat.append(block);
}

// Отправляет выбранные файлы по одному через /api/documents.
// Формат .docx проверяем до отправки, а ошибку по одному файлу не даём смешать с остальными.
async function handleUpload(event) {
    event.preventDefault();
    const selectedFiles = elements.fileInput.files
        ? Array.from(elements.fileInput.files)
        : [];
    if (!selectedFiles.length) {
        showUploadStatus("Выберите файл .docx.", "error");
        return;
    }

    const total = selectedFiles.length;
    isUploading = true;
    elements.uploadButton.disabled = true;
    elements.fileInput.disabled = true;
    renderDocuments();
    let uploaded = 0;
    const errors = [];
    let singleError = null;

    try {
        for (let index = 0; index < total; index++) {
            const file = selectedFiles[index];
            if (total === 1) {
                showUploadStatus("Загрузка и обработка…", "loading");
            } else {
                showUploadStatus(
                    `Загрузка ${index + 1} из ${total}: ${file.name}`,
                    "loading",
                );
            }
            if (!file.name.toLowerCase().endsWith(".docx")) {
                const detail = "Поддерживаются только файлы .docx";
                if (total === 1) {
                    singleError = detail;
                } else {
                    errors.push(`${file.name}: ${detail}`);
                }
                continue;
            }
            try {
                const formData = new FormData();
                formData.append("file", file);
                const response = await fetch("/api/documents", {
                    method: "POST",
                    body: formData,
                });
                if (!response.ok) {
                    const detail = await extractError(
                        response,
                        "Не удалось загрузить документ.",
                    );
                    if (total === 1) {
                        singleError = detail;
                    } else {
                        errors.push(`${file.name}: ${detail}`);
                    }
                    continue;
                }
                uploaded += 1;
                await loadDocuments();
            } catch (error) {
                const detail = "Не удалось загрузить файл. Проверьте соединение с сервером.";
                if (total === 1) {
                    singleError = detail;
                } else {
                    errors.push(`${file.name}: ${detail}`);
                }
            }
        }

        if (total === 1) {
            if (singleError) {
                showUploadStatus(singleError, "error");
            } else {
                showUploadStatus("Документ загружен.", "success");
            }
        } else {
            const lines = [`Загружено ${uploaded} из ${total}.`];
            if (errors.length > 0) {
                lines.push("", ...errors);
            }
            showUploadStatus(
                lines.join("\n"),
                errors.length > 0 ? "error" : "success",
            );
        }
        elements.uploadForm.reset();
        updateFileName();
    } finally {
        isUploading = false;
        renderDocuments();
        elements.uploadButton.disabled = false;
        elements.fileInput.disabled = false;
    }
}

// Отправляет вопрос на /api/ask и рисует полученный ответ.
async function handleAsk(event) {
    event.preventDefault();
    if (isAsking) {
        return;
    }
    const question = elements.questionInput.value.trim();
    if (!question) {
        showAskError("Введите вопрос.");
        return;
    }

    clearAskError();
    clearAnswer();
    elements.askButton.disabled = true;
    isAsking = true;
    showAskStatus();

    try {
        const response = await fetch("/api/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question }),
        });
        if (!response.ok) {
            const message = await extractError(response, "Не удалось получить ответ.");
            showAskError(message);
            return;
        }
        const data = await response.json();
        renderAnswer(question, data.answer || "", data.sources || []);
        elements.questionInput.value = "";
    } catch (error) {
        showAskError(
            "Не удалось получить ответ. Проверьте соединение с сервером.",
        );
    } finally {
        hideAskStatus();
        elements.askButton.disabled = false;
        isAsking = false;
    }
}

// Enter отправляет вопрос, Shift+Enter оставляет перенос строки.
elements.uploadForm.addEventListener("submit", handleUpload);
elements.fileInput.addEventListener("change", updateFileName);
elements.askForm.addEventListener("submit", handleAsk);
elements.questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        if (typeof elements.askForm.requestSubmit === "function") {
            elements.askForm.requestSubmit();
        } else {
            elements.askButton.click();
        }
    }
});

// Начальное состояние страницы: пустой список, пустой ответ, затем подгрузка документов.
async function initializeApp() {
    updateFileName();
    renderDocuments();
    clearAnswer();
    await loadDocuments();
}

document.addEventListener("DOMContentLoaded", initializeApp);
