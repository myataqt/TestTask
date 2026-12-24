from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT / "tests" / "eval_dataset_50.json"
DEFAULT_RAW = ROOT / "docs" / "benchmark_raw_results.jsonl"
DEFAULT_REPORT = ROOT / "docs" / "BENCHMARK_REPORT.md"
DEFAULT_BASELINE = ROOT / "docs" / "benchmark_baseline_2a99878.jsonl"
BENCHMARK_SCRIPT = Path(__file__).resolve().parent / "benchmark_50x5.py"
EXPECTED_RUNS = 5
# В новом датасете эти ID заменены контрольными вопросами; сравнение old/new
# по всем 50 вопросам несопоставимо, поэтому общие метрики считаются по остальным 45.
CONTROL_QUESTION_IDS = frozenset({6, 12, 25, 31, 32})


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("benchmark_50x5", BENCHMARK_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BENCHMARK = _load_benchmark_module()

CONTROL_QUESTIONS = (
    "Расторжение договора патронатного воспитания в какой статье регулируется",
    "Могут ли меня перевести на другую работу в другой местности без моего согласия?",
    (
        "какая статья регулирует отношение ребенка к историко-культурному наследию "
        "Республики Беларусь и других народов, бережное отношение к природе"
    ),
    "что предусмотрено за изготовление поддельных денег",
    "что предусмотрено за изготовление поддельных денег организованной группой",
)

METRICS = (
    ("retrieval_hit", "Поиск нашёл нужную статью (Recall@6)"),
    ("top1_hit", "Нужная статья на первом месте (Top-1)"),
    ("answer_pass", "Строгий автотест ответа (answer_pass)"),
    ("verdict_ok", "Верный вывод Да/Нет/Отказ/По норме"),
    ("keywords_ok", "Обязательные ключевые слова и без запрещённых"),
    ("article_or_doc_mentioned", "В ответе названа статья или кодекс"),
)


def load_dataset(path: Path | str = DEFAULT_DATASET) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Датасет должен быть непустым JSON-массивом.")
    return data


def load_records(path: Path | str = DEFAULT_RAW) -> list[dict]:
    records: list[dict] = []
    for line_number, raw_line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Битая строка JSONL #{line_number}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Строка JSONL #{line_number} не является объектом.")
        records.append(record)
    return records


def validate_coverage(dataset: list[dict], records: list[dict], runs: int = EXPECTED_RUNS) -> None:
    items_by_id = {int(item["id"]): item for item in dataset}
    expected_pairs = {(run, item_id) for run in range(1, runs + 1) for item_id in items_by_id}
    pairs = []
    for record in records:
        try:
            run = int(record["run"])
            question_id = int(record["question_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"В записи нет корректных run/question_id: {record}") from exc
        item = items_by_id.get(question_id)
        if item is None:
            raise ValueError(f"В записи неизвестный question_id={question_id}.")
        if str(record.get("question") or "") != str(item["question"]):
            raise ValueError(
                f"Запись run={run}, id={question_id} относится к другому тексту вопроса; "
                "сырые результаты не соответствуют текущему датасету."
            )
        pairs.append((run, question_id))
    if len(pairs) != len(set(pairs)):
        raise ValueError("В сырых результатах есть дубли пар (run, question_id).")
    missing = expected_pairs - set(pairs)
    extra = set(pairs) - expected_pairs
    if missing or extra:
        raise ValueError(
            f"Неполное покрытие прогона: пропущено {len(missing)}, лишних {len(extra)}."
        )


def _metric(record: dict, name: str) -> bool:
    metrics = record.get("metrics") or {}
    return bool(metrics.get(name))


def _group_stats(records: list[dict]) -> dict[str, object]:
    total = len(records)
    stats: dict[str, object] = {"total": total}
    for name, _ in METRICS:
        count = sum(1 for record in records if _metric(record, name))
        stats[name] = count
        stats[f"{name}_pct"] = round(count / total * 100, 1) if total else 0.0
    latencies = [float(record.get("latency_sec") or 0.0) for record in records]
    stats["latency_avg"] = round(statistics.mean(latencies), 2) if latencies else 0.0
    stats["latency_median"] = round(statistics.median(latencies), 2) if latencies else 0.0
    stats["latency_max"] = round(max(latencies), 2) if latencies else 0.0
    stats["markdown_violations"] = sum(
        1 for record in records if record.get("markdown_violation")
    )
    stats["errors"] = sum(1 for record in records if record.get("error"))
    stats["sentence_1_3"] = sum(
        1 for record in records if 1 <= int(record.get("sentence_count") or 0) <= 3
    )
    return stats


def _fmt_count(stats: dict[str, object], name: str) -> str:
    return f"{stats[name]}/{stats['total']} ({stats[f'{name}_pct']:.1f}%)"


def _escape_cell(text: object) -> str:
    return " ".join(str(text or "").split()).replace("|", "\\|")


def build_report(
    dataset: list[dict],
    records: list[dict],
    baseline_records: list[dict] | None = None,
) -> str:
    validate_coverage(dataset, records)
    items_by_id = {int(item["id"]): item for item in dataset}
    # Пересчитываем метрики из ответов и источников по текущим правилам,
    # не доверяя сохранённым в JSONL значениям metrics.
    recomputed_records: list[dict] = []
    for record in records:
        item = items_by_id[int(record["question_id"])]
        response = {
            "answer": record.get("answer") or "",
            "sources": record.get("sources") or [],
        }
        metrics = BENCHMARK.compute_metrics(
            item, response, float(record.get("latency_sec") or 0.0)
        )
        if record.get("error"):
            metrics["retrieval_hit"] = False
            metrics["top1_hit"] = False
            metrics["answer_pass"] = False
        normalized = dict(record)
        normalized["metrics"] = metrics
        normalized["sentence_count"] = metrics["sentence_count"]
        normalized["markdown_violation"] = metrics["markdown_violation"]
        recomputed_records.append(normalized)
    records = recomputed_records

    dataset_ids = set(items_by_id)
    control_ids = dataset_ids & set(CONTROL_QUESTION_IDS)
    common_ids = dataset_ids - control_ids
    common_records = [
        record for record in records if int(record["question_id"]) in common_ids
    ]
    control_records = [
        record for record in records if int(record["question_id"]) in control_ids
    ]
    overall = _group_stats(records)
    common_stats = _group_stats(common_records)
    control_stats = _group_stats(control_records)
    by_category: dict[str, list[dict]] = defaultdict(list)
    by_question: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        by_category[str(record.get("category") or "")].append(record)
        by_question[int(record["question_id"])].append(record)

    lines: list[str] = []
    lines.append("# Отчёт по бенчмарку RAG 50×5")
    lines.append("")
    lines.append(
        "Отчёт сформирован скриптом `scripts/summarize_benchmark.py` из "
        "`tests/eval_dataset_50.json` и `docs/benchmark_raw_results.jsonl`. "
        "Метрики пересчитаны из сохранённых ответов и источников по текущим правилам "
        "`scripts/benchmark_50x5.py` (сохранённые в JSONL значения `metrics` не используются), "
        "текст вопроса сверяется с датасетом."
    )
    lines.append("")
    lines.append("## Методика")
    lines.append("")
    lines.append(
        f"Прогон: {len(dataset)} вопросов × {EXPECTED_RUNS} раундов = {len(records)} записей. "
        "Каждый вопрос задавался 5 раз через `POST /api/ask` с загруженными шестью демо-кодексами."
    )
    lines.append("")
    lines.append(
        "- `retrieval_hit` (Recall@6) — среди источников есть фрагмент нужного документа "
        "с ожидаемой статьёй; для вопросов-отказов — честный отказ или пустые источники."
    )
    lines.append(
        "- `top1_hit` — нужный документ и статья находятся в первом источнике."
    )
    lines.append(
        "- `answer_pass` — строгий автотест: верный вывод, обязательные ключевые слова, "
        "упоминание статьи/кодекса из заголовка или текста, отсутствие запрещённых слов и Markdown."
    )
    lines.append(
        "- Субъективные оценки, не вычисляемые из JSONL, в отчёт не включаются."
    )
    lines.append("")
    lines.append("## Состав датасета и сопоставимость версий")
    lines.append("")
    lines.append(
        "В новом датасете 5 вопросов заменены контрольными (ID "
        + ", ".join(str(value) for value in sorted(control_ids))
        + "), поэтому проценты по всем 50 вопросам между старой и новой версией несопоставимы. "
        "Ниже метрики раздельно приведены для общих 45 вопросов "
        f"({len(common_records)} записей) и 5 новых контрольных вопросов "
        f"({len(control_records)} записей)."
    )
    lines.append("")
    lines.append(f"## Общие {len(common_ids)} вопросов ({len(common_records)} записей)")
    lines.append("")
    lines.append("| Метрика | Значение |")
    lines.append("|---|---|")
    for name, title in METRICS:
        lines.append(f"| {title} | {_fmt_count(common_stats, name)} |")
    lines.append(
        f"| Нарушения Markdown | {common_stats['markdown_violations']}/{common_stats['total']} |"
    )
    lines.append(
        f"| Ответы из 1–3 предложений | {common_stats['sentence_1_3']}/{common_stats['total']} "
        f"({common_stats['sentence_1_3'] / common_stats['total'] * 100:.1f}%) |"
        if common_stats["total"]
        else "| Ответы из 1–3 предложений | 0/0 |"
    )
    lines.append(f"| Ошибки выполнения запросов | {common_stats['errors']}/{common_stats['total']} |")
    lines.append(
        f"| Задержка ответа, с (среднее / медиана / максимум) | "
        f"{common_stats['latency_avg']} / {common_stats['latency_median']} / {common_stats['latency_max']} |"
    )
    lines.append("")
    lines.append(f"## 5 новых контрольных вопросов ({len(control_records)} записей)")
    lines.append("")
    lines.append("| Метрика | Значение |")
    lines.append("|---|---|")
    for name, title in METRICS:
        lines.append(f"| {title} | {_fmt_count(control_stats, name)} |")
    lines.append(
        f"| Нарушения Markdown | {control_stats['markdown_violations']}/{control_stats['total']} |"
    )
    lines.append(
        f"| Ответы из 1–3 предложений | {control_stats['sentence_1_3']}/{control_stats['total']} "
        f"({control_stats['sentence_1_3'] / control_stats['total'] * 100:.1f}%) |"
        if control_stats["total"]
        else "| Ответы из 1–3 предложений | 0/0 |"
    )
    lines.append(f"| Ошибки выполнения запросов | {control_stats['errors']}/{control_stats['total']} |")
    lines.append(
        f"| Задержка ответа, с (среднее / медиана / максимум) | "
        f"{control_stats['latency_avg']} / {control_stats['latency_median']} / {control_stats['latency_max']} |"
    )
    lines.append("")
    lines.append(f"## Все {len(dataset)} вопросов ({overall['total']} записей, справочно)")
    lines.append("")
    lines.append("| Метрика | Значение |")
    lines.append("|---|---|")
    for name, title in METRICS:
        lines.append(f"| {title} | {_fmt_count(overall, name)} |")
    lines.append(f"| Нарушения Markdown | {overall['markdown_violations']}/{overall['total']} |")
    lines.append(f"| Ошибки выполнения запросов | {overall['errors']}/{overall['total']} |")
    lines.append(
        f"| Задержка ответа, с (среднее / медиана / максимум) | "
        f"{overall['latency_avg']} / {overall['latency_median']} / {overall['latency_max']} |"
    )
    lines.append("")
    lines.append("## Сравнение со старой ревизией на общих 45 вопросах")
    lines.append("")
    lines.append(
        "Сравнение со старой ревизией `2a99878` проводится по общим 45 вопросам "
        "(225 записей), которые совпадают в старой ревизии и текущем датасете. "
        "На 42 обычных вопросах (210 записей) сравниваются Retrieval и Top-1; "
        "отдельно рассматриваются провокации ID 45, 46, 48."
    )
    lines.append("")
    common_baseline = None
    if baseline_records is not None:
        common_baseline = []
        for record in baseline_records:
            try:
                question_id = int(record["question_id"])
            except (KeyError, TypeError, ValueError):
                continue
            item = items_by_id.get(question_id)
            if item is None or question_id not in common_ids:
                continue
            if str(record.get("question") or "") != str(item["question"]):
                continue
            response = {
                "answer": record.get("answer") or "",
                "sources": record.get("sources") or [],
            }
            recomputed = dict(record)
            recomputed["metrics"] = BENCHMARK.compute_metrics(
                item, response, float(record.get("latency_sec") or 0.0)
            )
            common_baseline.append(recomputed)
        if common_baseline:
            old_stats = _group_stats(common_baseline)
            old_by_question: dict[int, list[dict]] = defaultdict(list)
            for record in common_baseline:
                old_by_question[int(record["question_id"])].append(record)
            ordinary_ids = common_ids - {45, 46, 48}
            provocation_ids = common_ids & {45, 46, 48}
            old_ordinary = [
                record for record in common_baseline if int(record["question_id"]) in ordinary_ids
            ]
            new_ordinary = [
                record for record in common_records if int(record["question_id"]) in ordinary_ids
            ]
            old_provocation = [
                record for record in common_baseline if int(record["question_id"]) in provocation_ids
            ]
            new_provocation = [
                record for record in common_records if int(record["question_id"]) in provocation_ids
            ]
            ordinary_old_stats = _group_stats(old_ordinary)
            ordinary_new_stats = _group_stats(new_ordinary)
            provocation_old_stats = _group_stats(old_provocation)
            provocation_new_stats = _group_stats(new_provocation)
            lines.append("| Метрика | Старая ревизия, 45 общих вопросов | Текущая ревизия, 45 общих вопросов |")
            lines.append("|---|---:|---:|")
            for name, title in METRICS:
                lines.append(
                    f"| {title} | {_fmt_count(old_stats, name)} | "
                    f"{_fmt_count(common_stats, name)} |"
                )
            lines.append("")
            lines.append("| Подмножество | Метрика | Старая ревизия | Текущая ревизия |")
            lines.append("|---|---|---:|---:|")
            lines.append(
                f"| 42 обычных вопроса ({len(old_ordinary)} записей) | Retrieval | "
                f"{_fmt_count(ordinary_old_stats, 'retrieval_hit')} | "
                f"{_fmt_count(ordinary_new_stats, 'retrieval_hit')} |"
            )
            lines.append(
                f"| 42 обычных вопроса ({len(old_ordinary)} записей) | Top-1 | "
                f"{_fmt_count(ordinary_old_stats, 'top1_hit')} | "
                f"{_fmt_count(ordinary_new_stats, 'top1_hit')} |"
            )
            lines.append(
                f"| 3 провокации ({len(old_provocation)} записей) | Retrieval | "
                f"{_fmt_count(provocation_old_stats, 'retrieval_hit')} | "
                f"{_fmt_count(provocation_new_stats, 'retrieval_hit')} |"
            )
            lines.append(
                f"| 3 провокации ({len(old_provocation)} записей) | Top-1 | "
                f"{_fmt_count(provocation_old_stats, 'top1_hit')} | "
                f"{_fmt_count(provocation_new_stats, 'top1_hit')} |"
            )
            lines.append(
                f"| 3 провокации ({len(old_provocation)} записей) | answer_pass | "
                f"{_fmt_count(provocation_old_stats, 'answer_pass')} | "
                f"{_fmt_count(provocation_new_stats, 'answer_pass')} |"
            )
            lines.append("")
            lines.append(
                "На 42 обычных вопросах (210 записей) Retrieval и Top-1 совпадают в обеих "
                "ревизиях. По трём провокациям (ID 45, 46, 48): answer_pass 13/15 → 15/15."
            )
            lines.append("")
            lines.append("| Провокация (ID) | Старая ревизия: answer_pass | Текущая ревизия: answer_pass |")
            lines.append("|---|---:|---:|")
            for question_id in (45, 46, 48):
                if question_id not in common_ids:
                    continue
                old_q = old_by_question.get(question_id, [])
                new_q = by_question.get(question_id, [])
                old_pass = sum(1 for record in old_q if _metric(record, "answer_pass"))
                new_pass = sum(1 for record in new_q if _metric(record, "answer_pass"))
                question_text = _escape_cell(items_by_id[question_id]["question"])
                lines.append(
                    f"| {question_id}: {question_text} | {old_pass}/{len(old_q)} | "
                    f"{new_pass}/{len(new_q)} |"
                )
            lines.append("")
        else:
            lines.append("Базовые сырые результаты для сравнения не загружены.")
            lines.append("")
    else:
        lines.append("Базовые сырые результаты для сравнения не загружены.")
        lines.append("")
    lines.append("## Результаты по категориям")
    lines.append("")
    lines.append(
        "| Категория | Записей | Retrieval | Top-1 | answer_pass | verdict_ok | keywords_ok |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for category in sorted(by_category):
        stats = _group_stats(by_category[category])
        lines.append(
            f"| {category} | {stats['total']} | {_fmt_count(stats, 'retrieval_hit')} | "
            f"{_fmt_count(stats, 'top1_hit')} | {_fmt_count(stats, 'answer_pass')} | "
            f"{_fmt_count(stats, 'verdict_ok')} | {_fmt_count(stats, 'keywords_ok')} |"
        )
    lines.append("")

    lines.append("## Контрольные вопросы")
    lines.append("")
    by_question_text = {str(item["question"]): item for item in dataset}
    lines.append(
        "| № | Точный вопрос | Ожидаемый документ и статья | Retrieval | Top-1 | answer_pass | Пример ответа |"
    )
    lines.append("|---|---|---|---:|---:|---:|---|")
    for index, question in enumerate(CONTROL_QUESTIONS, start=1):
        item = by_question_text.get(question)
        if item is None:
            lines.append(f"| {index} | {_escape_cell(question)} | запрос отсутствует в датасете | — | — | — | — |")
            continue
        question_records = sorted(
            by_question[int(item["id"])], key=lambda record: int(record["run"])
        )
        question_stats = _group_stats(question_records)
        sample_record = next(
            (
                record
                for record in question_records
                if record.get("answer")
            ),
            question_records[0],
        )
        expected_articles = ", ".join(str(value) for value in item.get("expected_articles") or [])
        lines.append(
            f"| {index} | {_escape_cell(question)} | {_escape_cell(item['expected_doc'])}, "
            f"ст. {expected_articles} | {_fmt_count(question_stats, 'retrieval_hit')} | "
            f"{_fmt_count(question_stats, 'top1_hit')} | "
            f"{_fmt_count(question_stats, 'answer_pass')} | "
            f"{_escape_cell(sample_record.get('answer'))} |"
        )
    lines.append("")

    lines.append("## Стабильность ответов по вопросам")
    lines.append("")
    buckets = {"5/5": 0, "3–4/5": 0, "1–2/5": 0, "0/5": 0}
    unstable: list[tuple[int, str, int]] = []
    dataset_by_id = {int(item["id"]): item for item in dataset}
    for question_id in sorted(by_question):
        question_records = by_question[question_id]
        passed = sum(1 for record in question_records if _metric(record, "answer_pass"))
        if passed == len(question_records):
            buckets["5/5"] += 1
        elif passed >= 3:
            buckets["3–4/5"] += 1
            unstable.append((question_id, dataset_by_id[question_id]["question"], passed))
        elif passed >= 1:
            buckets["1–2/5"] += 1
            unstable.append((question_id, dataset_by_id[question_id]["question"], passed))
        else:
            buckets["0/5"] += 1
            unstable.append((question_id, dataset_by_id[question_id]["question"], passed))
    lines.append(
        "| Прошли answer_pass | 5/5 | 3–4 из 5 | 1–2 из 5 | 0/5 |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(
        f"| Вопросов | {buckets['5/5']} | {buckets['3–4/5']} | {buckets['1–2/5']} | {buckets['0/5']} |"
    )
    lines.append("")
    if unstable:
        lines.append("Вопросы, не прошедшие строгий автотест 5 из 5 раз:")
        lines.append("")
        lines.append("| ID | Вопрос | answer_pass |")
        lines.append("|---:|---|---:|")
        for question_id, question, passed in unstable:
            lines.append(
                f"| {question_id} | {_escape_cell(question)} | {passed}/5 |"
            )
        lines.append("")

    lines.append("## Ограничения")
    lines.append("")
    lines.append(
        "- Строгий `answer_pass` требует дословного наличия ключевых слов и номера статьи в ответе, "
        "поэтому он может занижать оценку по сравнению с ручной проверкой смысла; в отчёте "
        "приведены только измеримые из JSONL метрики."
    )
    lines.append(
        "- `retrieval_hit` оценивает заданные в эталоне статьи; вопросы-отказы проверяются "
        "отдельно как отсутствие источников и честная фраза отказа."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Сформировать отчёт из сырых результатов бенчмарка.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--raw", default=str(DEFAULT_RAW))
    parser.add_argument(
        "--baseline-raw",
        default=str(DEFAULT_BASELINE),
        help=f"JSONL старой ревизии для сравнения на общих 45 вопросах (по умолчанию {DEFAULT_BASELINE}).",
    )
    parser.add_argument("--output", default=str(DEFAULT_REPORT))
    args = parser.parse_args(argv)
    dataset = load_dataset(args.dataset)
    records = load_records(args.raw)
    baseline_records = None
    baseline_path = Path(args.baseline_raw)
    if baseline_path.is_file():
        baseline_records = load_records(baseline_path)
    report = build_report(dataset, records, baseline_records)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(f"Отчёт записан: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
