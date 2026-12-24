from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "summarize_benchmark.py"


def load_summary():
    spec = importlib.util.spec_from_file_location("summarize_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


summary = load_summary()


def _item(question_id: int, category: str, question: str) -> dict:
    return {
        "id": question_id,
        "category": category,
        "question": question,
        "expected_doc": "Трудовой кодекс",
        "expected_articles": ["33"],
        "expected_answer_summary": "Нет. Не допускается.",
        "must_contain_keywords": ["согласия"],
    }


def _record(run: int, item: dict, passed: bool, latency: float) -> dict:
    answer = (
        "Нет, статья 33 Трудового кодекса: только с согласия работника."
        if passed
        else "Нет."
    )
    return {
        "run": run,
        "question_id": item["id"],
        "category": item["category"],
        "question": item["question"],
        "answer": answer,
        "sources": [
            {
                "document_id": 1,
                "filename": "Трудовой кодекс Республики Беларусь.docx",
                "ordinal": 1,
                "text": (
                    "Документ: «Трудовой кодекс Республики Беларусь». "
                    "Статья 33. Временный перевод\n"
                    "Временный перевод в другую местность допускается только с согласия работника."
                ),
            }
        ],
        "metrics": {
            "retrieval_hit": True,
            "top1_hit": True,
            "answer_pass": passed,
            "verdict_ok": passed,
            "keywords_ok": passed,
            "article_or_doc_mentioned": True,
        },
        "latency_sec": latency,
        "markdown_violation": False,
        "sentence_count": 1,
        "error": None,
    }


def test_build_report_counts_metrics_from_records_and_has_no_uncomputed_accuracy_claim():
    dataset = [
        _item(1, "exceptions", "Можно ли без согласия?"),
        _item(2, "colloquial", "Можно ли без согласия на словах?"),
    ]
    records = []
    for run in range(1, 6):
        records.append(_record(run, dataset[0], True, 10.0 + run))
        records.append(_record(run, dataset[1], passed=run != 5, latency=20.0))

    report = summary.build_report(dataset, records)

    assert "10/10 (100.0%)" in report
    assert "9/10 (90.0%)" in report
    assert "| exceptions | 5 | 5/5 (100.0%) | 5/5 (100.0%) | 5/5 (100.0%) |" in report
    assert "| colloquial | 5 | 5/5 (100.0%) | 5/5 (100.0%) | 4/5 (80.0%) |" in report
    assert "3–4 из 5" in report
    assert "83,2" not in report


def test_build_report_recomputes_metrics_from_answers_instead_of_stored_values():
    dataset = [_item(1, "exceptions", "Можно ли без согласия?")]
    records = [_record(run, dataset[0], True, 10.0) for run in range(1, 6)]
    for record in records:
        record["metrics"] = {
            "retrieval_hit": False,
            "top1_hit": False,
            "answer_pass": False,
            "verdict_ok": False,
            "keywords_ok": False,
            "article_or_doc_mentioned": False,
        }

    report = summary.build_report(dataset, records)

    assert "5/5 (100.0%)" in report
    assert "answer_pass" in report
    assert "5/5 (100.0%)" in report


def test_validate_coverage_rejects_missing_duplicate_and_changed_question():
    dataset = [_item(1, "exceptions", "Вопрос")]
    records = [_record(run, dataset[0], True, 1.0) for run in range(1, 6)]

    summary.validate_coverage(dataset, records)

    with pytest.raises(ValueError):
        summary.validate_coverage(dataset, records[:-1])
    with pytest.raises(ValueError):
        summary.validate_coverage(dataset, records + [records[0]])
    changed = [dict(record) for record in records]
    changed[0]["question"] = "Другой вопрос"
    with pytest.raises(ValueError):
        summary.validate_coverage(dataset, changed)


def test_committed_report_matches_generated_from_raw_results():
    report_path = ROOT / "docs" / "BENCHMARK_REPORT.md"
    assert report_path.is_file(), "Нет единого отчёта docs/BENCHMARK_REPORT.md"
    baseline_path = summary.DEFAULT_BASELINE
    baseline = summary.load_records(baseline_path) if baseline_path.is_file() else None
    expected = summary.build_report(
        summary.load_dataset(),
        summary.load_records(),
        baseline,
    )
    report = report_path.read_text(encoding="utf-8")
    assert report == expected
    assert "Общие 45 вопросов (225 записей)" in report
    assert "5 новых контрольных вопросов (25 записей)" in report
    assert "несопоставимы" in report
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/BENCHMARK_REPORT.md" in readme
    assert (ROOT / "docs" / "work_summary.docx").is_file()
