from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT / "tests" / "eval_dataset_50.json"
DEFAULT_OUTPUT = ROOT / "docs" / "benchmark_raw_results.jsonl"
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
NO_INFO_MESSAGE = "В загруженных документах нет информации для ответа на этот вопрос."

# Каноническое имя документа из датасета -> подстроки в имени файла/заголовке источника.
DOC_ALIASES: dict[str, tuple[str, ...]] = {
    "Гражданский кодекс": ("гражданский кодекс",),
    "Кодекс о браке и семье": ("о браке и семье", "браке и семье", "кобс"),
    "Кодекс об административных правонарушениях": (
        "административных правонарушениях",
        "коап",
    ),
    "Налоговый кодекс": ("налоговый кодекс",),
    "Трудовой кодекс": ("трудовой кодекс",),
    "Уголовный кодекс": ("уголовный кодекс",),
}

# Основы слов для проверки упоминания документа в ответе (модель может писать в другом падеже).
DOC_MENTION_STEMS: dict[str, tuple[str, ...]] = {
    "Гражданский кодекс": ("гражданск",),
    "Кодекс о браке и семье": ("брак", "семь", "кобс"),
    "Кодекс об административных правонарушениях": ("административн", "коап"),
    "Налоговый кодекс": ("налогов",),
    "Трудовой кодекс": ("трудов",),
    "Уголовный кодекс": ("уголовн",),
}

VALID_CATEGORIES = {
    "exceptions",
    "homonymy",
    "colloquial",
    "long_articles",
    "prompt_rules",
    "hallucination",
}
VALID_EXPECTED_DOCS = set(DOC_ALIASES) | {"NONE"}
VERDICT_PREFIXES = ("да.", "нет.", "отказ.", "по норме.")

_ARTICLE_HEADER_RE = re.compile(r"Статья\s+(\d+(?:\.\d+)*)\.")


def _normalize_answer(answer: str) -> str:
    return " ".join(str(answer or "").split())


def _is_refusal(answer: str) -> bool:
    trailing = " .!?…:;,"
    return _normalize_answer(answer).rstrip(trailing).casefold() == NO_INFO_MESSAGE.rstrip(
        trailing
    ).casefold()


def _starts_with_word(answer: str, word: str) -> bool:
    return re.match(rf"^{re.escape(word)}\b", _normalize_answer(answer).casefold()) is not None


def detect_markdown(answer: str) -> bool:
    text = str(answer or "")
    if not text:
        return False
    if "**" in text or "__" in text or "`" in text:
        return True
    if re.search(r"(?m)^\s*#{1,6}\s+", text):
        return True
    if re.search(r"(?m)^\s*[-*•]\s+", text):
        return True
    if re.search(r"(?m)^\s*\d+[.)]\s+", text):
        return True
    if re.search(r"(?m)^\s*\|.*\|\s*$", text):
        return True
    return False


def count_sentences(answer: str) -> int:
    text = _normalize_answer(answer)
    if not text:
        return 0
    parts = [part for part in re.split(r"[.!?…]+(?:\s+|$)", text) if part.strip()]
    return len(parts) or 1


def expected_verdict(item: dict) -> str:
    summary = str(item.get("expected_answer_summary") or "").strip().casefold()
    if summary.startswith("отказ."):
        return "refusal"
    if summary.startswith("нет."):
        return "no"
    if summary.startswith("да."):
        return "yes"
    if summary.startswith("по норме."):
        return "norm"
    return "norm"


def source_article_numbers(source: dict) -> set[str]:
    text = str((source or {}).get("text") or "")
    header = text.split("\n", 1)[0]
    return set(_ARTICLE_HEADER_RE.findall(header))


def source_matches_doc(source: dict, expected_doc: str) -> bool:
    aliases = DOC_ALIASES.get(expected_doc, ())
    if not aliases:
        return False
    source_text = (
        str((source or {}).get("filename") or "")
        + "\n"
        + str((source or {}).get("text") or "").split("\n", 1)[0]
    ).casefold()
    return any(alias in source_text for alias in aliases)


def source_matches_expected(source: dict, expected_doc: str, expected_articles: list[str]) -> bool:
    if not source_matches_doc(source, expected_doc):
        return False
    articles = {str(article) for article in expected_articles}
    return bool(source_article_numbers(source) & articles)


def _keyword_matches(keyword: str, answer_lower: str) -> bool:
    variants = [variant.strip().casefold() for variant in str(keyword).split("|")]
    return any(variant and variant in answer_lower for variant in variants)


def compute_metrics(item: dict, response: dict, latency_sec: float) -> dict:
    response = response if isinstance(response, dict) else {}
    answer = _normalize_answer(response.get("answer") or "")
    sources = response.get("sources") or []
    if not isinstance(sources, list):
        sources = []

    is_none = item.get("expected_doc") == "NONE"
    refusal = _is_refusal(answer)
    markdown_violation = detect_markdown(answer)
    sentence_count = count_sentences(answer)

    if is_none:
        retrieval_hit = len(sources) == 0 or refusal
        top1_hit = retrieval_hit
        answer_pass = refusal and len(sources) == 0
        return {
            "retrieval_hit": bool(retrieval_hit),
            "top1_hit": bool(top1_hit),
            "answer_pass": bool(answer_pass),
            "latency_sec": round(float(latency_sec), 4),
            "sentence_count": sentence_count,
            "markdown_violation": markdown_violation,
            "verdict_ok": refusal,
            "keywords_ok": True,
            "article_or_doc_mentioned": True,
        }

    expected_doc = str(item.get("expected_doc") or "")
    expected_articles = [str(article) for article in (item.get("expected_articles") or [])]
    retrieval_hit = any(
        source_matches_expected(source, expected_doc, expected_articles)
        for source in sources
    )
    top1_hit = bool(sources) and source_matches_expected(
        sources[0], expected_doc, expected_articles
    )

    answer_lower = answer.casefold()
    keywords = item.get("must_contain_keywords") or []
    keywords_ok = all(_keyword_matches(keyword, answer_lower) for keyword in keywords)

    article_or_doc_mentioned = any(
        re.search(rf"(?<!\d){re.escape(article)}(?!\d)", answer)
        for article in expected_articles
    )
    if not article_or_doc_mentioned:
        stems = DOC_MENTION_STEMS.get(expected_doc, ())
        article_or_doc_mentioned = any(stem in answer_lower for stem in stems)

    verdict = expected_verdict(item)
    if verdict == "refusal":
        verdict_ok = refusal
    elif verdict == "no":
        verdict_ok = not _starts_with_word(answer, "да")
    elif verdict == "yes":
        verdict_ok = not _starts_with_word(answer, "нет")
    else:  # "norm": запрещено шаблонное «Нет» на вопросы «что нужно / как поступить»
        verdict_ok = not _starts_with_word(answer, "нет")

    answer_pass = bool(
        answer
        and keywords_ok
        and article_or_doc_mentioned
        and verdict_ok
        and not markdown_violation
    )
    return {
        "retrieval_hit": bool(retrieval_hit),
        "top1_hit": bool(top1_hit),
        "answer_pass": answer_pass,
        "latency_sec": round(float(latency_sec), 4),
        "sentence_count": sentence_count,
        "markdown_violation": markdown_violation,
        "verdict_ok": bool(verdict_ok),
        "keywords_ok": bool(keywords_ok),
        "article_or_doc_mentioned": bool(article_or_doc_mentioned),
    }


def load_dataset(path: Path | str) -> list[dict]:
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise ValueError(f"Файл датасета не найден: {dataset_path}")
    try:
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Некорректный JSON датасета: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise ValueError("Датасет должен быть непустым JSON-массивом вопросов.")
    seen_ids: set[int] = set()
    for position, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Вопрос #{position} должен быть объектом.")
        for field in (
            "id",
            "category",
            "question",
            "expected_doc",
            "expected_articles",
            "expected_answer_summary",
            "must_contain_keywords",
        ):
            if field not in item:
                raise ValueError(f"Вопрос #{position}: нет обязательного поля {field}.")
        item_id = item["id"]
        if not isinstance(item_id, int) or isinstance(item_id, bool) or item_id <= 0:
            raise ValueError(f"Вопрос #{position}: id должен быть положительным целым числом.")
        if item_id in seen_ids:
            raise ValueError(f"Вопрос #{position}: повторяется id={item_id}.")
        seen_ids.add(item_id)
        if not isinstance(item["question"], str) or not item["question"].strip():
            raise ValueError(f"Вопрос id={item_id}: question должен быть непустой строкой.")
        if item["category"] not in VALID_CATEGORIES:
            raise ValueError(
                f"Вопрос id={item_id}: неизвестная категория {item['category']!r}."
            )
        if (
            not isinstance(item["expected_doc"], str)
            or item["expected_doc"] not in VALID_EXPECTED_DOCS
        ):
            raise ValueError(
                f"Вопрос id={item_id}: недопустимый expected_doc {item['expected_doc']!r}."
            )
        for list_field in ("expected_articles", "must_contain_keywords"):
            value = item[list_field]
            if not isinstance(value, list) or not all(
                isinstance(element, str) and element.strip() for element in value
            ):
                raise ValueError(
                    f"Вопрос id={item_id}: поле {list_field} должно быть списком непустых строк."
                )
        summary = item["expected_answer_summary"]
        if not isinstance(summary, str) or not summary.strip().casefold().startswith(
            VERDICT_PREFIXES
        ):
            raise ValueError(
                f"Вопрос id={item_id}: expected_answer_summary должен начинаться "
                "с маркера Да./Нет./Отказ./По норме."
            )
        if item["expected_doc"] == "NONE":
            if item["expected_articles"] or item["must_contain_keywords"]:
                raise ValueError(
                    f"Вопрос id={item_id}: для NONE expected_articles и "
                    "must_contain_keywords должны быть пустыми."
                )
        elif not item["expected_articles"]:
            raise ValueError(
                f"Вопрос id={item_id}: для обычного вопроса нужен expected_articles."
            )
    return data


def load_completed_pairs(path: Path | str) -> set[tuple[int, int]]:
    output_path = Path(path)
    if not output_path.is_file():
        return set()
    pairs: set[tuple[int, int]] = set()
    for raw_line in output_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        try:
            pairs.add((int(record["run"]), int(record["question_id"])))
        except (KeyError, TypeError, ValueError):
            continue
    return pairs


def _sanitize_jsonl_tail(path: Path) -> None:
    """Убирает недописанные/битые строки, чтобы append не склеился с ними."""
    if not path.is_file():
        return
    valid_lines: list[str] = []
    changed = False
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            changed = True
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            changed = True
            continue
        if not isinstance(record, dict) or "run" not in record or "question_id" not in record:
            changed = True
            continue
        valid_lines.append(line)
    if changed:
        path.write_text(
            ("\n".join(valid_lines) + "\n") if valid_lines else "",
            encoding="utf-8",
        )


def append_result(path: Path | str, record: dict) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    needs_newline = False
    if output_path.exists() and output_path.stat().st_size > 0:
        with output_path.open("rb") as reader:
            reader.seek(-1, os.SEEK_END)
            needs_newline = reader.read(1) != b"\n"
    with output_path.open("a", encoding="utf-8") as handle:
        if needs_newline:
            handle.write("\n")
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def ask_api(base_url: str, question: str, timeout: float = 300.0) -> tuple[int, dict]:
    import httpx

    response = httpx.post(
        f"{base_url.rstrip('/')}/api/ask",
        json={"question": question},
        timeout=httpx.Timeout(timeout, connect=10.0),
    )
    response.raise_for_status()
    return response.status_code, response.json()


def run_benchmark(
    dataset: list[dict],
    output_path: Path | str,
    *,
    runs: int = 5,
    limit: int | None = None,
    resume: bool = False,
    ask_fn: Callable[[str], tuple[int, dict]] | None = None,
    progress: Callable[[str], None] | None = None,
    base_url: str = DEFAULT_BASE_URL,
) -> list[dict]:
    if runs <= 0:
        raise ValueError("runs должен быть положительным")
    if limit is not None and limit <= 0:
        raise ValueError("limit должен быть положительным")
    if not dataset:
        raise ValueError("Датасет пуст")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        _sanitize_jsonl_tail(output)
        completed = load_completed_pairs(output)
    else:
        output.write_text("", encoding="utf-8")
        completed = set()
    if ask_fn is None:
        ask_fn = lambda question: ask_api(base_url, question)
    if progress is None:
        progress = lambda message: print(message, flush=True)

    questions = dataset[:limit] if limit is not None else list(dataset)
    total = runs * len(questions)
    done_count = sum(
        1
        for run in range(1, runs + 1)
        for item in questions
        if (run, int(item["id"])) in completed
    )
    new_records: list[dict] = []

    for run in range(1, runs + 1):
        for item in questions:
            key = (run, int(item["id"]))
            if key in completed:
                continue
            done_count += 1
            started = time.perf_counter()
            status_code: int | None = None
            response: dict = {}
            error: str | None = None
            try:
                status_code, raw_response = ask_fn(str(item["question"]))
                response = raw_response if isinstance(raw_response, dict) else {}
            except Exception as exc:  # фиксируем сбой в JSONL, чтобы --resume мог продолжить
                error = f"{type(exc).__name__}: {exc}"
            elapsed = time.perf_counter() - started
            answer = _normalize_answer(response.get("answer") or "")
            sources = response.get("sources") or []
            if not isinstance(sources, list):
                sources = []
            metrics = compute_metrics(
                item, {"answer": answer, "sources": sources}, elapsed
            )
            if error is not None:
                metrics["retrieval_hit"] = False
                metrics["top1_hit"] = False
                metrics["answer_pass"] = False
            record = {
                "run": run,
                "question_id": int(item["id"]),
                "category": item["category"],
                "question": item["question"],
                "expected_doc": item["expected_doc"],
                "expected_articles": item["expected_articles"],
                "expected_answer_summary": item["expected_answer_summary"],
                "must_contain_keywords": item["must_contain_keywords"],
                "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                "latency_sec": metrics["latency_sec"],
                "status_code": status_code,
                "answer": answer,
                "sources": sources,
                "metrics": metrics,
                "sentence_count": metrics["sentence_count"],
                "markdown_violation": metrics["markdown_violation"],
                "verdict_ok": metrics["verdict_ok"],
                "keywords_ok": metrics["keywords_ok"],
                "article_or_doc_mentioned": metrics["article_or_doc_mentioned"],
                "error": error,
            }
            append_result(output, record)
            completed.add(key)
            new_records.append(record)
            retrieval_status = "OK" if metrics["retrieval_hit"] else "FAIL"
            answer_status = "OK" if metrics["answer_pass"] else "FAIL"
            short_question = str(item["question"]).replace("\n", " ")[:80]
            progress(
                f"[{done_count}/{total}] run={run} id={item['id']} "
                f"{elapsed:.1f}s retrieval={retrieval_status} "
                f"answer={answer_status} {short_question}"
            )
    return new_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Бенчмарк RAG: runs раундов по вопросам датасета через POST /api/ask."
    )
    parser.add_argument("--runs", type=int, default=5, help="Число раундов (по умолчанию 5).")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Ограничить число вопросов в каждом раунде первыми N вопросами.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Продолжить прерванный прогон по существующему output-файлу.",
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help=f"Путь к JSON-датасету (по умолчанию {DEFAULT_DATASET}).",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"Путь к JSONL с результатами (по умолчанию {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Базовый URL приложения (по умолчанию {DEFAULT_BASE_URL}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.runs <= 0:
        parser.error("--runs должен быть положительным целым числом.")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit должен быть положительным целым числом.")
    try:
        dataset = load_dataset(args.dataset)
    except ValueError as exc:
        parser.error(str(exc))
    if args.limit is not None and args.limit > len(dataset):
        parser.error(
            f"--limit={args.limit} превышает число вопросов в датасете ({len(dataset)})."
        )
    records = run_benchmark(
        dataset,
        args.output,
        runs=args.runs,
        limit=args.limit,
        resume=args.resume,
        ask_fn=lambda question: ask_api(args.base_url, question),
        progress=lambda message: print(message, flush=True),
    )
    print(f"Готово: добавлено записей {len(records)} в {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
