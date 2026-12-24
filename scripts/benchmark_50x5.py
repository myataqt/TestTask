from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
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
_NEGATIVE_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:нет|нельзя|невозможно|запрещено|запрещена|запрещены|запрещается|недопустимо)\b"
    r"|не\s+(?:допускается|допускаются|разрешается|разрешаются|разрешено|разрешены|"
    r"может|могут|является|являются|требуется|требуются|подлежит|подлежат|"
    r"освобождается|освобождаются|наступает|наступают|признается|признаётся|"
    r"признаются|вправе|имеет|имеют|предусмотрено|предусмотрена|предусмотрены|"
    r"устанавливается|устанавливаются|считается|считаются|прекращается|"
    r"прекращаются|влечет|влечёт|влекут|грозит|распространяется|распространяются)\b"
    r")",
    re.IGNORECASE,
)
_NEGATIVE_BODY_RE = re.compile(
    r"\b(?:нет|нельзя|невозможно|запрещено|запрещена|запрещены|запрещается|недопустимо)\b"
    r"|\bне\s+(?:допускается|допускаются|разрешается|разрешаются|разрешено|разрешены|"
    r"может|могут|является|являются|требуется|требуются|подлежит|подлежат|"
    r"освобождается|освобождаются|наступает|наступают|признается|признаётся|"
    r"признаются|вправе|имеет|имеют|предусмотрено|предусмотрена|предусмотрены|"
    r"устанавливается|устанавливаются|считается|считаются|прекращается|"
    r"прекращаются|влечет|влечёт|влекут|грозит|распространяется|распространяются)\b",
    re.IGNORECASE,
)
_POSITIVE_PREFIX_RE = re.compile(
    r"^(?:да|можно|допускается|допускаются|разрешается|разрешаются|разрешено|"
    r"разрешены|возможно)\b",
    re.IGNORECASE,
)
_POSITIVE_BODY_RE = re.compile(
    r"\b(?:да|можно|допускается|допускаются|разрешается|разрешаются|разрешено|"
    r"разрешены|возможно|вправе|освобождается|освобождаются|прекращается|"
    r"прекращаются|наступает|наступают|признается|признаётся|признаются|"
    r"считается|считаются|требуется|требуются|устанавливается|устанавливаются|"
    r"имеет\s+право|имеют\s+право|может\s+быть|могут\s+быть|может|могут)\b",
    re.IGNORECASE,
)
_FIRST_SENTENCE_RE = re.compile(r"^.*?(?:[.!?…](?=\s|$)|\n|$)", re.UNICODE)


def _normalize_answer(answer: str) -> str:
    return " ".join(str(answer or "").split())


def _is_refusal(answer: str) -> bool:
    trailing = " .!?…:;,"
    return _normalize_answer(answer).rstrip(trailing).casefold() == NO_INFO_MESSAGE.rstrip(
        trailing
    ).casefold()


def detect_verdict_prefix(answer: str) -> str:
    """Распознаёт только явный вывод в начале ответа: yes / no / unknown."""
    text = _normalize_answer(answer).casefold()
    if not text:
        return "unknown"
    if _NEGATIVE_PREFIX_RE.match(text):
        return "no"
    if _POSITIVE_PREFIX_RE.match(text):
        return "yes"
    return "unknown"


def detect_verdict(answer: str) -> str:
    """Распознаёт вывод: сначала по началу, затем по первому предложению.

    модель может начать ответ со ссылки «Согласно статье N …», поэтому
    во втором шаге ищем отрицательную/положительную конструкцию в первом
    предложении (отрицание проверяется раньше утверждения).
    """
    leading = detect_verdict_prefix(answer)
    if leading != "unknown":
        return leading
    text = _normalize_answer(answer).casefold()
    match = _FIRST_SENTENCE_RE.match(text)
    first_sentence = match.group(0) if match else text
    if _NEGATIVE_BODY_RE.search(first_sentence):
        return "no"
    if _POSITIVE_BODY_RE.search(first_sentence):
        return "yes"
    return "unknown"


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
    forbidden = item.get("must_not_contain") or []
    if any(_keyword_matches(keyword, answer_lower) for keyword in forbidden):
        keywords_ok = False

    article_mentioned = any(
        re.search(rf"(?<!\d){re.escape(article)}(?!\d)", answer)
        for article in expected_articles
    )
    article_or_doc_mentioned = article_mentioned
    if not article_or_doc_mentioned:
        stems = DOC_MENTION_STEMS.get(expected_doc, ())
        article_or_doc_mentioned = any(stem in answer_lower for stem in stems)

    verdict = expected_verdict(item)
    detected = detect_verdict(answer)
    if verdict == "refusal":
        verdict_ok = refusal
    elif verdict == "no":
        verdict_ok = detected == "no"
    elif verdict == "yes":
        verdict_ok = detected == "yes"
    else:  # "norm": запрещено шаблонное «Нет» в начале ответа
        verdict_ok = detect_verdict_prefix(answer) != "no"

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
        forbidden = item.get("must_not_contain", [])
        if not isinstance(forbidden, list) or not all(
            isinstance(element, str) and element.strip() for element in forbidden
        ):
            raise ValueError(
                f"Вопрос id={item_id}: поле must_not_contain должно быть списком непустых строк."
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


def _record_matches_expected_question(
    record: dict, expected_questions: dict[int, str] | None
) -> bool:
    if expected_questions is None:
        return True
    try:
        question_id = int(record["question_id"])
    except (KeyError, TypeError, ValueError):
        return False
    expected = expected_questions.get(question_id)
    if expected is None:
        return False
    return str(record.get("question") or "") == expected


def load_completed_pairs(
    path: Path | str, expected_questions: dict[int, str] | None = None
) -> set[tuple[int, int]]:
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
        if not _record_matches_expected_question(record, expected_questions):
            continue
        try:
            pairs.add((int(record["run"]), int(record["question_id"])))
        except (KeyError, TypeError, ValueError):
            continue
    return pairs


def _sanitize_jsonl_tail(
    path: Path, expected_questions: dict[int, str] | None = None
) -> None:
    """Убирает недописанные/битые строки и записи от другого текста вопроса."""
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
        if not _record_matches_expected_question(record, expected_questions):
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
    questions = dataset[:limit] if limit is not None else list(dataset)
    expected_questions = {int(item["id"]): str(item["question"]) for item in questions}
    if resume:
        _sanitize_jsonl_tail(output, expected_questions)
        completed = load_completed_pairs(output, expected_questions)
    else:
        output.write_text("", encoding="utf-8")
        completed = set()
    if ask_fn is None:
        ask_fn = lambda question: ask_api(base_url, question)
    if progress is None:
        progress = lambda message: print(message, flush=True)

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
                "must_not_contain": item.get("must_not_contain", []),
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


def parse_question_ids(raw: str, dataset: list[dict]) -> list[int]:
    """Разбирает CSV из --question-ids и проверяет ID по текущему датасету."""
    if raw is None or not str(raw).strip():
        raise ValueError("--question-ids требует непустой список ID через запятую.")
    known_ids = {int(item["id"]) for item in dataset}
    result: list[int] = []
    seen: set[int] = set()
    for part in str(raw).split(","):
        token = part.strip()
        if not token:
            raise ValueError("В --question-ids есть пустой элемент между запятыми.")
        try:
            value = int(token)
        except ValueError as exc:
            raise ValueError(f"Некорректный ID вопроса в --question-ids: {token!r}.") from exc
        if value <= 0:
            raise ValueError(f"ID вопроса должен быть положительным: {value}.")
        if value in seen:
            raise ValueError(f"ID вопроса повторяется в --question-ids: {value}.")
        if value not in known_ids:
            raise ValueError(f"Вопрос с id={value} отсутствует в датасете.")
        seen.add(value)
        result.append(value)
    return result


def _read_jsonl_records(path: Path) -> list[tuple[str, dict]]:
    records: list[tuple[str, dict]] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Битая строка JSONL #{line_number} в {path}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Строка JSONL #{line_number} в {path} не является объектом.")
        records.append((line, record))
    return records


def merge_jsonl_results(
    target_path: Path | str,
    staged_path: Path | str,
    dataset: list[dict],
    question_ids: set[int],
    runs: int,
) -> int:
    """Атомарно заменяет в целевом JSONL записи выбранных вопросов, сохраняя остальные строки."""
    target = Path(target_path)
    staged = Path(staged_path)
    if not target.is_file():
        raise ValueError(f"Целевой JSONL не найден: {target}")
    if not staged.is_file():
        raise ValueError(f"Staged JSONL не найден: {staged}")
    if not question_ids:
        raise ValueError("Для merge не выбран ни один вопрос.")
    questions_by_id = {int(item["id"]): str(item["question"]) for item in dataset}
    unknown_ids = sorted(question_ids - set(questions_by_id))
    if unknown_ids:
        raise ValueError(f"В датасете нет вопросов для merge: {unknown_ids}.")
    if runs <= 0:
        raise ValueError("runs должен быть положительным.")

    target_rows = _read_jsonl_records(target)
    target_keys: set[tuple[int, int]] = set()
    for line_number, (_, record) in enumerate(target_rows, start=1):
        try:
            key = (int(record["run"]), int(record["question_id"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"В целевом JSONL неполные/некорректные run или question_id в строке #{line_number}."
            ) from exc
        if key in target_keys:
            raise ValueError(f"В целевом JSONL дублируется пара run/question_id={key}.")
        target_keys.add(key)

    staged_rows = _read_jsonl_records(staged)
    new_lines_by_key: dict[tuple[int, int], str] = {}
    for line_number, (line, record) in enumerate(staged_rows, start=1):
        try:
            key = (int(record["run"]), int(record["question_id"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"В staged JSONL неполные/некорректные run или question_id в строке #{line_number}."
            ) from exc
        if key in new_lines_by_key:
            raise ValueError(f"В staged JSONL дублируется пара run/question_id={key}.")
        question_id, run = key[1], key[0]
        if question_id not in question_ids:
            raise ValueError(
                f"В staged JSONL есть неожиданный question_id={question_id} вне --question-ids."
            )
        if not (1 <= run <= runs):
            raise ValueError(f"В staged JSONL недопустимый run={run} для id={question_id}.")
        expected_question = questions_by_id.get(question_id)
        if str(record.get("question") or "") != expected_question:
            raise ValueError(
                f"В staged JSONL текст вопроса id={question_id} не совпадает с датасетом."
            )
        if record.get("error"):
            raise ValueError(
                f"В staged JSONL есть ошибка выполнения для run={run}, id={question_id}: "
                f"{record.get('error')}."
            )
        new_lines_by_key[key] = line

    expected_keys = {
        (run, question_id)
        for run in range(1, runs + 1)
        for question_id in question_ids
    }
    missing_staged = expected_keys - set(new_lines_by_key)
    if missing_staged:
        sample = sorted(missing_staged)[:5]
        raise ValueError(
            f"В staged JSONL не хватает {len(missing_staged)} записей, например {sample}."
        )

    merged_lines: list[str] = []
    written_keys: set[tuple[int, int]] = set()
    for line, record in target_rows:
        key = (int(record["run"]), int(record["question_id"]))
        if key[1] in question_ids:
            if key not in new_lines_by_key:
                continue
            merged_lines.append(new_lines_by_key[key])
            written_keys.add(key)
        else:
            # Строки остальных вопросов переносим как есть, чтобы не менять их содержимое.
            merged_lines.append(line)
    for key in sorted(expected_keys, key=lambda item: (item[0], item[1])):
        if key not in written_keys:
            merged_lines.append(new_lines_by_key[key])
            written_keys.add(key)

    final_keys: set[tuple[int, int]] = set()
    for line in merged_lines:
        record = json.loads(line)
        key = (int(record["run"]), int(record["question_id"]))
        if key in final_keys:
            raise ValueError(f"После merge получилась дублирующаяся запись {key}.")
        final_keys.add(key)

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write("\n".join(merged_lines) + "\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return len(merged_lines)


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
        default=None,
        help=f"Путь к JSONL с результатами (по умолчанию {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Базовый URL приложения (по умолчанию {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--question-ids",
        default=None,
        help="Запустить только указанные ID вопросов через запятую, например 6,45,46,48.",
    )
    parser.add_argument(
        "--merge-into",
        default=None,
        help=(
            "После успешного прогона заменить в указанном JSONL только записи "
            "перезапущенных question_id, сохранив остальные строки."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.runs <= 0:
        parser.error("--runs должен быть положительным целым числом.")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit должен быть положительным целым числом.")
    if args.merge_into and args.resume:
        parser.error("--merge-into несовместим с --resume: перезапуск выбранных ID идёт заново.")
    if args.question_ids is not None and args.limit is not None:
        parser.error("--question-ids несовместим с --limit.")
    try:
        dataset = load_dataset(args.dataset)
    except ValueError as exc:
        parser.error(str(exc))
    if args.limit is not None and args.limit > len(dataset):
        parser.error(
            f"--limit={args.limit} превышает число вопросов в датасете ({len(dataset)})."
        )

    selected_ids: list[int] | None = None
    run_dataset = dataset
    if args.question_ids is not None:
        try:
            selected_ids = parse_question_ids(args.question_ids, dataset)
        except ValueError as exc:
            parser.error(str(exc))
        selected_set = set(selected_ids)
        # Сохраняем исходный порядок датасета, а не порядок перечисления ID.
        run_dataset = [item for item in dataset if int(item["id"]) in selected_set]
        if not run_dataset:
            parser.error("--question-ids не выбрал ни одного вопроса.")

    merge_target = Path(args.merge_into) if args.merge_into else None
    explicit_output = Path(args.output) if args.output is not None else None
    staged_path: Path | None = None
    temp_staging = False
    if merge_target is not None:
        if explicit_output is not None and explicit_output.resolve() == merge_target.resolve():
            parser.error("--output не должен совпадать с --merge-into.")
        if explicit_output is None:
            merge_target.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(
                prefix=f".{merge_target.name}.staged.",
                suffix=".jsonl",
                dir=merge_target.parent,
            )
            os.close(fd)
            staged_path = Path(temp_name)
            output_path = staged_path
            temp_staging = True
        else:
            staged_path = explicit_output
            output_path = explicit_output
    else:
        output_path = explicit_output if explicit_output is not None else DEFAULT_OUTPUT

    if merge_target is not None:
        effective_dataset = (
            run_dataset[: args.limit] if args.limit is not None else run_dataset
        )
        merge_question_ids = {int(item["id"]) for item in effective_dataset}
    else:
        merge_question_ids = set()

    try:
        records = run_benchmark(
            run_dataset,
            output_path,
            runs=args.runs,
            limit=args.limit,
            resume=False if merge_target is not None else args.resume,
            ask_fn=lambda question: ask_api(args.base_url, question),
            progress=lambda message: print(message, flush=True),
        )
        if merge_target is not None:
            merged_total = merge_jsonl_results(
                merge_target,
                staged_path or output_path,
                dataset,
                merge_question_ids,
                args.runs,
            )
            print(
                f"Обновлено записей {len(records)} в {merge_target} "
                f"(всего строк в JSONL: {merged_total})",
                flush=True,
            )
        else:
            print(f"Готово: добавлено записей {len(records)} в {output_path}", flush=True)
    finally:
        if temp_staging and staged_path is not None:
            staged_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
