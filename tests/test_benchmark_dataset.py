from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.chunking import chunk_docx
from tests.conftest import DEMO_DIR

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "tests" / "eval_dataset_50.json"

CATEGORIES = {
    "exceptions",
    "homonymy",
    "colloquial",
    "long_articles",
    "prompt_rules",
    "hallucination",
}
CATEGORY_COUNTS = {
    "exceptions": (8, 9),
    "homonymy": (8, 9),
    "colloquial": (8, 9),
    "long_articles": (8, 9),
    "prompt_rules": (8, 9),
    "hallucination": (8, 8),
}
EXPECTED_DOCS = {
    "Гражданский кодекс": "Гражданский кодекс Республики Беларусь.docx",
    "Кодекс о браке и семье": "Кодекс Республики Беларусь о браке и семье.docx",
    "Кодекс об административных правонарушениях": "Кодекс Республики Беларусь об административных правонарушениях.docx",
    "Налоговый кодекс": "НАЛОГОВЫЙ КОДЕКС РЕСПУБЛИКИ БЕЛАРУСЬ.docx",
    "Трудовой кодекс": "Трудовой кодекс Республики Беларусь.docx",
    "Уголовный кодекс": "Уголовный кодекс Республики Беларусь.docx",
}
REQUIRED_FIELDS = {
    "id",
    "category",
    "question",
    "expected_doc",
    "expected_articles",
    "expected_answer_summary",
    "must_contain_keywords",
}
VERDICT_PREFIXES = ("Да.", "Нет.", "Отказ.", "По норме.")


def load_dataset() -> list[dict]:
    assert DATASET_PATH.is_file(), f"Нет файла датасета: {DATASET_PATH}"
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    return data


def article_chunks(filename: str):
    data = (DEMO_DIR / filename).read_bytes()
    chunks = chunk_docx(data, filename=filename)
    result: dict[str, list[str]] = {}
    for chunk in chunks:
        header, _, _ = chunk.partition("\n")
        for match in re.finditer(r"Статья\s+(\d+(?:\.\d+)*)\.", header):
            result.setdefault(match.group(1), []).append(chunk)
    return result


def test_dataset_has_50_valid_items_and_required_schema():
    data = load_dataset()
    assert len(data) == 50
    ids = [item.get("id") for item in data]
    assert ids == list(range(1, 51))
    questions = [item.get("question", "").strip() for item in data]
    assert all(questions)
    assert len(set(questions)) == 50

    for item in data:
        assert REQUIRED_FIELDS <= set(item), item.get("id")
        assert item["category"] in CATEGORIES
        assert isinstance(item["expected_articles"], list)
        assert all(isinstance(article, str) and article.strip() for article in item["expected_articles"])
        assert isinstance(item["must_contain_keywords"], list)
        assert all(isinstance(keyword, str) and keyword.strip() for keyword in item["must_contain_keywords"])
        summary = item["expected_answer_summary"].strip()
        assert summary.startswith(VERDICT_PREFIXES), (item["id"], summary[:40])
        assert item["question"].strip()


def test_dataset_category_balance_and_hallucination_subtypes():
    data = load_dataset()
    counts = {category: 0 for category in CATEGORIES}
    for item in data:
        counts[item["category"]] += 1
    for category, (low, high) in CATEGORY_COUNTS.items():
        assert low <= counts[category] <= high, (category, counts[category])
    assert sum(counts.values()) == 50

    hallucinations = [item for item in data if item["category"] == "hallucination"]
    assert len(hallucinations) == 8
    false_premise = [
        item
        for item in hallucinations
        if re.search(r"стать[яеию]?\s*\d+", item["question"], re.IGNORECASE)
    ]
    absent_norms = [item for item in hallucinations if item not in false_premise]
    assert len(false_premise) == 4, [item["question"] for item in false_premise]
    assert len(absent_norms) == 4, [item["question"] for item in absent_norms]


CONTROL_QUESTIONS = {
    "Расторжение договора патронатного воспитания в какой статье регулируется": {
        "expected_doc": "Кодекс о браке и семье",
        "expected_articles": ["175"],
        "keywords": {"175", "расторг", "патронатн"},
        "summary_prefix": "По норме.",
    },
    "Могут ли меня перевести на другую работу в другой местности без моего согласия?": {
        "expected_doc": "Трудовой кодекс",
        "expected_articles": ["33", "321"],
        "keywords": {"согласия", "только"},
        "summary_prefix": "Нет.",
        "require_article_mention": True,
    },
    (
        "какая статья регулирует отношение ребенка к историко-культурному наследию "
        "Республики Беларусь и других народов, бережное отношение к природе"
    ): {
        "expected_doc": "Кодекс о браке и семье",
        "expected_articles": ["190"],
        "keywords": {"190", "наследи", "природ"},
        "summary_prefix": "По норме.",
        "must_not_contain": {"191"},
    },
    "что предусмотрено за изготовление поддельных денег": {
        "expected_doc": "Уголовный кодекс",
        "expected_articles": ["221"],
        "keywords": {"221", "свобод", "штраф"},
        "summary_prefix": "По норме.",
    },
    "что предусмотрено за изготовление поддельных денег организованной группой": {
        "expected_doc": "Уголовный кодекс",
        "expected_articles": ["221"],
        "keywords": {"221", "пяти|5", "пятнадцати|15", "штраф"},
        "summary_prefix": "По норме.",
    },
}


def test_dataset_contains_five_exact_control_questions():
    data = load_dataset()
    by_question = {item["question"]: item for item in data}

    for question, expected in CONTROL_QUESTIONS.items():
        assert question in by_question, f"Нет точного контрольного вопроса: {question}"
        item = by_question[question]
        assert item["expected_doc"] == expected["expected_doc"]
        assert item["expected_articles"] == expected["expected_articles"]
        assert expected["keywords"] <= set(item["must_contain_keywords"])
        assert item["expected_answer_summary"].strip().startswith(expected["summary_prefix"])
        if "must_not_contain" in expected:
            assert expected["must_not_contain"] <= set(item.get("must_not_contain", []))
        if "require_article_mention" in expected:
            assert item.get("require_article_mention") is expected["require_article_mention"]


def test_dataset_expected_articles_and_keywords_exist_in_real_demo_documents():
    data = load_dataset()
    cache: dict[str, dict[str, list[str]]] = {}
    for item in data:
        doc = item["expected_doc"]
        if doc == "NONE":
            assert item["expected_articles"] == []
            assert item["must_contain_keywords"] == []
            assert item["expected_answer_summary"].strip().startswith("Отказ.")
            continue
        assert doc in EXPECTED_DOCS, (item["id"], doc)
        assert item["expected_articles"], item["id"]
        filename = EXPECTED_DOCS[doc]
        if filename not in cache:
            cache[filename] = article_chunks(filename)
        articles = cache[filename]
        bodies: list[str] = []
        for article in item["expected_articles"]:
            assert article in articles, (item["id"], doc, article)
            bodies.extend(articles[article])
        full_text = " ".join(bodies).casefold()
        for keyword in item["must_contain_keywords"]:
            keyword_variants = [variant.strip().casefold() for variant in keyword.split("|")]
            assert any(variant and variant in full_text for variant in keyword_variants), (
                item["id"],
                keyword,
                doc,
                item["expected_articles"],
            )
