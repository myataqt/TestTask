
from __future__ import annotations

import os
import sys
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

# Скрипт запускается из корня проекта, но путь считаем от своего файла — так надёжнее.
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("RAG_MODELS_DIR", ROOT / "models"))
# Версию и имя архива llama.cpp можно переопределить переменными окружения.
LLAMA_TAG = os.environ.get("RAG_LLAMA_TAG", "b13565")
LLAMA_ASSET = os.environ.get("RAG_LLAMA_ASSET", f"llama-{LLAMA_TAG}-bin-win-vulkan-x64.zip")

# Репозитории на Hugging Face и нужный файл модели.
EMBEDDING_REPO = "intfloat/multilingual-e5-small"
RERANKER_REPO = "BAAI/bge-reranker-v2-m3"
LLM_REPO = "unsloth/Qwen3.5-4B-GGUF"
LLM_FILENAME = "Qwen3.5-4B-Q4_K_M.gguf"


def log(message: str) -> None:
    # В Windows консоль может быть не в UTF-8, поэтому явно настраиваем вывод.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(message, flush=True)


def download_hf_models() -> None:
    # Модели скачиваются один раз. Если файл с весами уже есть, повторно ничего не качаем.
    embedding_dir = MODELS_DIR / "embedding"
    if not (embedding_dir / "model.safetensors").exists():
        log(f"Downloading embedding model {EMBEDDING_REPO} -> {embedding_dir}")
        # Берём только нужные форматы (safetensors, конфиги, токенизатор),
        # чтобы не тянуть лишние копии весов для onnx/openvino и т.п.
        snapshot_download(
            repo_id=EMBEDDING_REPO,
            local_dir=str(embedding_dir),
            allow_patterns=["*.json", "**/*.json", "*.safetensors", "*.model", "*.txt"],
            ignore_patterns=["onnx/*", "openvino/*", "*.bin", "*.onnx", "*.h5", "*.msgpack"],
        )
    else:
        log(f"Embedding model already present: {embedding_dir}")

    reranker_dir = MODELS_DIR / "reranker"
    if not (reranker_dir / "model.safetensors").exists():
        log(f"Downloading reranker model {RERANKER_REPO} -> {reranker_dir}")
        snapshot_download(
            repo_id=RERANKER_REPO,
            local_dir=str(reranker_dir),
            allow_patterns=["*.json", "**/*.json", "*.safetensors", "*.model", "*.txt"],
            ignore_patterns=["onnx/*", "openvino/*", "*.bin", "*.onnx", "*.h5", "*.msgpack"],
        )
    else:
        log(f"Reranker model already present: {reranker_dir}")

    # LLM лежит одним GGUF-файлом (формат llama.cpp), его качаем отдельно.
    llm_path = MODELS_DIR / LLM_FILENAME
    if not llm_path.exists():
        log(f"Downloading LLM {LLM_REPO}/{LLM_FILENAME} -> {llm_path}")
        hf_hub_download(
            repo_id=LLM_REPO,
            filename=LLM_FILENAME,
            local_dir=str(MODELS_DIR),
        )
    else:
        log(f"LLM already present: {llm_path}")


def download_file(url: str, destination: Path) -> None:
    # Скачиваем во временный .part-файл и переименовываем только после успешной загрузки.
    # Если интернет оборвётся, недокачанный архив не будет выглядеть как готовый.
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "model-downloader"})
    with urllib.request.urlopen(request, timeout=120) as response, temp_path.open("wb") as output:
        total = int(response.headers.get("Content-Length", "0") or 0)
        downloaded = 0
        while True:
            # Читаем кусками по 1 МБ, чтобы не держать весь архив в оперативной памяти.
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            downloaded += len(chunk)
            # Примерный прогресс: печатаем примерно раз в 50 МБ.
            if total and downloaded % (50 * 1024 * 1024) < 1024 * 1024:
                log(f"  {destination.name}: {downloaded / 1048576:.0f}/{total / 1048576:.0f} MB")
    temp_path.replace(destination)


def download_llama_binary() -> None:
    # Бинарник llama.cpp под Windows с поддержкой Vulkan — он нужен для запуска Qwen на NVIDIA.
    llama_dir = MODELS_DIR / "llama.cpp"
    existing = list(llama_dir.rglob("llama-server.exe")) if llama_dir.exists() else []
    if existing:
        log(f"llama.cpp server already present: {existing[0]}")
        return
    llama_dir.mkdir(parents=True, exist_ok=True)
    url = (
        f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{LLAMA_ASSET}"
    )
    archive = llama_dir / LLAMA_ASSET
    log(f"Downloading llama.cpp binary {LLAMA_ASSET} -> {archive}")
    download_file(url, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(llama_dir)
    # Проверяем, что после распаковки действительно появился сервер.
    extracted = list(llama_dir.rglob("llama-server.exe"))
    if not extracted:
        raise RuntimeError("В архиве llama.cpp не найден llama-server.exe")
    log(f"llama.cpp server ready: {extracted[0]}")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    download_hf_models()
    download_llama_binary()
    log("All models and llama.cpp are ready.")


if __name__ == "__main__":
    main()
