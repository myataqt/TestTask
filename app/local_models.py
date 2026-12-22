from __future__ import annotations

import atexit
import logging
import os
import socket
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """LLM нельзя запустить или она недоступна; текст ошибки можно показать пользователю."""


@dataclass(frozen=True)
class GpuDevice:
    id: str
    name: str


def parse_devices(output: str) -> list[GpuDevice]:
    # llama-server --list-devices печатает строки вида:
    #   Vulkan0: AMD Radeon(TM) Graphics (8151 MiB, 7743 MiB free)
    # Берём id до двоеточия и имя без скобок с объёмом памяти.
    devices: list[GpuDevice] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if ":" not in line:
            continue
        device_id, description = line.split(":", 1)
        device_id = device_id.strip()
        description = description.strip()
        if not device_id or not description:
            continue
        if device_id.lower().startswith("available"):
            continue
        name = description.split(" (", 1)[0].strip()
        if name:
            devices.append(GpuDevice(id=device_id, name=name))
    return devices


def select_gpu_device(
    devices: Sequence[GpuDevice], preferred: str | None = None
) -> GpuDevice | None:
    """Выбирает Vulkan-устройство или возвращает None для режима CPU.

    Если устройство задано явно (RAG_LLAMA_DEVICE), используем именно его.
    Значение "cpu" означает принудительный CPU-режим. Без явного выбора
    предпочитаем NVIDIA, но её отсутствие — не ошибка: вернём None, и
    llama-server запустится на CPU без --device и с -ngl 0.
    """
    if preferred:
        preferred = preferred.strip()
        if preferred.casefold() == "cpu":
            return None
        for device in devices:
            if device.id == preferred:
                return device
        raise LLMUnavailableError(
            f"Устройство {preferred} не найдено среди доступных видеокарт. "
            "Проверьте `llama-server --list-devices` или задайте RAG_LLAMA_DEVICE=cpu."
        )
    # Иначе ищем NVIDIA: она быстрее всего подходит для локальной LLM.
    # Если NVIDIA нет, не падаем, а переходим на CPU в LocalLlamaLLM.
    for device in devices:
        label = f"{device.id} {device.name}".lower()
        if any(
            marker in label for marker in ("nvidia", "geforce", "rtx", "quadro")
        ):
            return device
    return None


def find_llama_server(llama_dir: Path | str | None = None) -> Path:
    # Порядок поиска: переменная окружения -> папка models/llama.cpp -> PATH.
    env_server = os.environ.get("RAG_LLAMA_SERVER")
    if env_server and Path(env_server).is_file():
        return Path(env_server)
    if llama_dir is not None:
        directory = Path(llama_dir)
        if directory.exists():
            # Архив llama.cpp может быть распакован во вложенную папку, поэтому ищем рекурсивно.
            candidates = sorted(directory.rglob("llama-server.exe"))
            if not candidates:
                candidates = sorted(directory.rglob("llama-server"))
            if candidates:
                return candidates[0]
    for name in ("llama-server.exe", "llama-server"):
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            candidate = Path(entry) / name
            if candidate.is_file():
                return candidate
    raise LLMUnavailableError(
        "Не найден llama-server.exe. Запустите scripts/download_models.py "
        "или задайте переменную RAG_LLAMA_SERVER."
    )


def list_vulkan_devices(server_path: Path) -> list[GpuDevice]:
    # CREATE_NO_WINDOW не даёт лишнему окну консоли мелькать при проверке устройств на Windows.
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(
            [str(server_path), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=20,
            creationflags=creationflags,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise LLMUnavailableError(
            "Не удалось запустить llama-server для проверки видеокарты."
        ) from exc
    # llama.cpp пишет список устройств в stdout, но на всякий случай смотрим и stderr.
    output = (result.stdout or "") + "\n" + (result.stderr or "")
    return parse_devices(output)


class LocalE5Embedder:
    """Обёртка над multilingual-e5-small: превращает текст в векторы на CPU."""

    def __init__(self, model_name: str):
        self.model_name = str(model_name)
        model_path = Path(self.model_name)
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"Не найдена локальная модель: {model_path}. "
                "Запустите scripts/download_models.py."
            )
        # Импорт внутри конструктора: torch и sentence-transformers грузятся долго,
        # и не хочется тормозить запуск, если класс просто импортируют.
        from sentence_transformers import SentenceTransformer

        # CPU выбран намеренно: видеокарта остаётся свободной для Qwen,
        # а e5-small достаточно быстрая и на процессоре.
        # local_files_only=True гарантирует, что приложение не полезет в интернет за моделью.
        self._model = SentenceTransformer(
            self.model_name, device="cpu", local_files_only=True
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        # Модель e5 обучена с приставками: "passage:" для документов, "query:" для вопросов.
        inputs = [f"passage: {text}" for text in texts]
        vectors = self._model.encode(
            inputs,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [[float(value) for value in row] for row in np.asarray(vectors)]

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(
            [f"query: {text}"],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0]
        return [float(value) for value in vector]


class LocalReranker:
    """CrossEncoder-модель, которая оценивает пару «вопрос + фрагмент» числом от 0 до 1."""

    def __init__(self, model_name: str):
        self.model_name = str(model_name)
        model_path = Path(self.model_name)
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"Не найдена локальная модель: {model_path}. "
                "Запустите scripts/download_models.py."
            )
        from sentence_transformers import CrossEncoder

        # max_length=512 ограничивает длину пары, чтобы оценка 8 кандидатов не занимала слишком много времени.
        self._model = CrossEncoder(
            self.model_name, device="cpu", max_length=512, local_files_only=True
        )

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(query, passage) for passage in passages]
        scores = self._model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False,
        )
        # Приводим результат к обычному списку float, чтобы не тащить numpy-типы наружу.
        values = np.asarray(scores, dtype=np.float64).reshape(-1).tolist()
        return [float(value) for value in values]


class LocalLlamaLLM:
    """Запускает локальный llama-server с Qwen на GPU или CPU и общается с ним по HTTP."""

    def __init__(
        self,
        model_path: Path | str,
        llama_dir: Path | str | None = None,
        context_size: int | None = None,
        gpu_layers: int = 99,
        preferred_device: str | None = None,
    ) -> None:
        # Сначала проверяем файл модели и настройки — до запуска процесса.
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise LLMUnavailableError(
                f"Локальная модель не найдена: {self.model_path}. "
                "Запустите scripts/download_models.py."
            )
        self.gpu_layers = int(gpu_layers)
        if self.gpu_layers < 0:
            raise LLMUnavailableError(
                "Число слоёв LLM на GPU (RAG_LLM_GPU_LAYERS) "
                "должно быть неотрицательным: 0 включает CPU-режим."
            )
        # Явный выбор устройства: "cpu" — принудительный CPU-режим,
        # "auto" или пустое значение — автоматический выбор GPU/CPU.
        requested_device = (
            preferred_device
            if preferred_device is not None
            else os.environ.get("RAG_LLAMA_DEVICE") or ""
        ).strip()
        if requested_device.casefold() in {"", "auto"}:
            requested_device = None

        # Ищем llama-server и пытаемся выбрать GPU через Vulkan.
        # Без NVIDIA или при явном RAG_LLAMA_DEVICE=cpu работаем на CPU:
        # llama-server получит -ngl 0 и не получит --device.
        self._server_path = find_llama_server(llama_dir)
        self.device_id: str | None = None
        self.device_name = "CPU"
        if self.gpu_layers == 0 or (
            requested_device is not None and requested_device.casefold() == "cpu"
        ):
            self.gpu_layers = 0
        else:
            try:
                devices = list_vulkan_devices(self._server_path)
                selected = select_gpu_device(devices, requested_device)
            except LLMUnavailableError as exc:
                if requested_device is not None:
                    # Пользователь явно попросил конкретное GPU — не подменяем молча.
                    raise
                logger.warning(
                    "Не удалось определить Vulkan-устройства (%s); "
                    "LLM будет запущена на CPU.",
                    exc,
                )
                selected = None
            if selected is None:
                if requested_device is not None:
                    raise LLMUnavailableError(
                        f"Устройство {requested_device} недоступно. "
                        "Проверьте `llama-server --list-devices` или задайте "
                        "RAG_LLAMA_DEVICE=cpu."
                    )
                logger.warning(
                    "Видеокарта NVIDIA не найдена; LLM будет запущена на CPU. "
                    "Это медленнее, но приложение продолжит работать. "
                    "Для другой Vulkan-видеокарты задайте RAG_LLAMA_DEVICE=<id>."
                )
                self.gpu_layers = 0
            else:
                self.device_id = selected.id
                self.device_name = selected.name

        self._context_size = int(
            context_size or os.environ.get("RAG_LLM_CTX", "4096")
        )
        self._process: subprocess.Popen | None = None
        self._client: httpx.Client | None = None
        self._base_url = ""
        self._log_file = None
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        if self.gpu_layers == 0:
            logger.info(
                "LLM Qwen запускается на CPU (без выгрузки слоёв на GPU, -ngl 0)"
            )
        else:
            logger.info(
                "LLM Qwen запускается на GPU: %s (%s), слоёв на GPU: %s",
                self.device_name,
                self.device_id,
                self.gpu_layers,
            )
        # Страховка на случай нештатного завершения процесса приложения.
        atexit.register(self.close)
        self._start_server()

    @staticmethod
    def _free_port() -> int:
        # Просим ОС выдать свободный порт (0), затем сразу освобождаем его и используем номер для llama-server.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    @staticmethod
    def build_command(
        server_path: Path,
        model_path: Path,
        port: int,
        device_id: str | None,
        gpu_layers: int,
        context_size: int = 4096,
    ) -> list[str]:
        # Отдельный метод, чтобы команду было легко проверить тестами и глазами.
        command = [
            str(server_path),
            "-m",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(context_size),
            "-ngl",
            str(gpu_layers),
        ]
        # В CPU-режиме (gpu_layers=0) устройство не выбираем: llama-server
        # должен работать на CPU и не получать --device.
        if device_id is not None and gpu_layers > 0:
            command.extend(["--device", device_id])
        command.extend(
            [
                "--parallel",
                "1",
                "--jinja",
                "--reasoning",
                "off",
                "--no-webui",
            ]
        )
        return command

    def _start_server(self) -> None:
        port = self._free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        # Вывод llama-server пишем в файл: при проблемах запуска его будет легко посмотреть.
        log_path = self.model_path.parent / "llama-server.log"
        self._log_file = log_path.open("ab")
        command = self.build_command(
            self._server_path,
            self.model_path,
            port,
            self.device_id,
            self.gpu_layers,
            self._context_size,
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._process = subprocess.Popen(
            command,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        # Долгие запросы (загрузка модели, генерация) могут занимать десятки секунд,
        # поэтому общий таймаут большой, а на установку соединения — короткий.
        self._client = httpx.Client(timeout=httpx.Timeout(300.0, connect=5.0))
        # Ждём, пока llama-server загрузит модель и начнёт отвечать на /health (до 180 секунд).
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                self.close()
                raise RuntimeError(
                    f"llama-server завершился с кодом {self._process.returncode}. "
                    f"Смотрите лог: {log_path}"
                )
            try:
                response = self._client.get(f"{self._base_url}/health")
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        self.close()
        raise RuntimeError(f"llama-server не запустился за 180 секунд. Лог: {log_path}")

    def generate(self, messages: Sequence[dict[str, str]]) -> str:
        if self._client is None:
            raise RuntimeError("llama-server не запущен")
        # Низкая температура — чтобы ответы были стабильными и ближе к тексту документов.
        # stream=False: нам нужен ответ целиком, а не по частям.
        payload = {
            "messages": [dict(message) for message in messages],
            "temperature": 0.1,
            "top_p": 0.9,
            "max_tokens": 512,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        response = self._client.post(
            f"{self._base_url}/v1/chat/completions",
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"].get("content") or ""
        return str(content).strip()

    def close(self) -> None:
        # Метод идемпотентный: его вызывают и при штатной остановке, и из atexit.
        if self._client is not None:
            self._client.close()
            self._client = None
        process = self._process
        self._process = None
        if process is not None and process.poll() is None:
            # Сначала просим завершиться мягко, потом при необходимости убиваем.
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
