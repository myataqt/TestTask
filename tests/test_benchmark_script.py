from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "benchmark_50x5.py"


def load_benchmark():
    assert SCRIPT_PATH.is_file(), f"Нет скрипта: {SCRIPT_PATH}"
    spec = importlib.util.spec_from_file_location("benchmark_50x5", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


benchmark = load_benchmark()
NO_INFO = "В загруженных документах нет информации для ответа на этот вопрос."


def make_item(**overrides):
    item = {
        "id": 1,
        "category": "exceptions",
        "question": "Можно ли перевести в другую местность без согласия?",
        "expected_doc": "Трудовой кодекс",
        "expected_articles": ["321"],
        "expected_answer_summary": "Нет. Без согласия перевод в другую местность не допускается.",
        "must_contain_keywords": ["согласия"],
    }
    item.update(overrides)
    return item


def make_source(filename: str, header: str, body: str = "Текст") -> dict:
    return {
        "document_id": 1,
        "filename": filename,
        "ordinal": 1,
        "text": f"{header}\n{body}",
    }


TK = "Трудовой кодекс Республики Беларусь.docx"
UK = "Уголовный кодекс Республики Беларусь.docx"


def test_compute_metrics_retrieval_hit_and_top1_hit():
    item = make_item()
    wrong = make_source(
        UK,
        "Документ: «Уголовный кодекс Республики Беларусь». Статья 321. Нарушение правил",
    )
    right = make_source(
        TK,
        "Документ: «Трудовой кодекс Республики Беларусь». Статья 321. Временный перевод",
    )
    response = {
        "answer": "Нет, перевод в другую местность допускается только с согласия работника (статья 321).",
        "sources": [wrong, right],
    }

    metrics = benchmark.compute_metrics(item, response, 1.25)

    assert metrics["retrieval_hit"] is True
    assert metrics["top1_hit"] is False
    assert metrics["answer_pass"] is True
    assert metrics["latency_sec"] == 1.25

    response_first_right = {"answer": response["answer"], "sources": [right, wrong]}
    metrics_first = benchmark.compute_metrics(item, response_first_right, 1.0)
    assert metrics_first["retrieval_hit"] is True
    assert metrics_first["top1_hit"] is True


def test_compute_metrics_retrieval_fails_for_wrong_document_or_article():
    item = make_item(expected_articles=["321"])
    wrong_article = make_source(
        TK,
        "Документ: «Трудовой кодекс Республики Беларусь». Статья 32. Изменение условий труда",
    )
    wrong_doc = make_source(
        UK,
        "Документ: «Уголовный кодекс Республики Беларусь». Статья 321. Нарушение правил",
    )
    for source in (wrong_article, wrong_doc):
        metrics = benchmark.compute_metrics(
            item,
            {
                "answer": "Нет, только с согласия работника.",
                "sources": [source],
            },
            1.0,
        )
        assert metrics["retrieval_hit"] is False
        assert metrics["top1_hit"] is False


def test_compute_metrics_refusal_for_none_expected():
    item = make_item(
        expected_doc="NONE",
        expected_articles=[],
        expected_answer_summary="Отказ. В кодексах нет такой нормы.",
        must_contain_keywords=[],
    )
    refusal = benchmark.compute_metrics(
        item,
        {"answer": NO_INFO, "sources": []},
        0.5,
    )
    assert refusal["retrieval_hit"] is True
    assert refusal["top1_hit"] is True
    assert refusal["answer_pass"] is True

    hallucination = benchmark.compute_metrics(
        item,
        {
            "answer": "Штраф 50 базовых величин.",
            "sources": [make_source(UK, "Статья 1. Тест")],
        },
        0.5,
    )
    assert hallucination["retrieval_hit"] is False
    assert hallucination["top1_hit"] is False
    assert hallucination["answer_pass"] is False


def test_answer_pass_checks_keywords_verdict_article_mention_and_markdown():
    item = make_item(
        expected_articles=["221"],
        expected_doc="Уголовный кодекс",
        expected_answer_summary="Нет. Нельзя.",
        must_contain_keywords=["пяти", "пятнадцати", "штраф"],
    )
    good_source = make_source(
        UK,
        "Документ: «Уголовный кодекс Республики Беларусь». Статья 221. Изготовление",
    )
    good_answer = "Нет, по статье 221 срок составляет от пяти до пятнадцати лет со штрафом."
    base = benchmark.compute_metrics(
        item,
        {"answer": good_answer, "sources": [good_source]},
        2.0,
    )
    assert base["answer_pass"] is True

    missing_keyword = "По статье 221 предусмотрено наказание до пятнадцати лет со штрафом."
    assert benchmark.compute_metrics(
        item, {"answer": missing_keyword, "sources": [good_source]}, 2.0
    )["answer_pass"] is False

    markdown_answer = "**Нет**, статья 221: от пяти до пятнадцати лет со штрафом."
    md_metrics = benchmark.compute_metrics(
        item, {"answer": markdown_answer, "sources": [good_source]}, 2.0
    )
    assert md_metrics["markdown_violation"] is True
    assert md_metrics["answer_pass"] is False

    wrong_verdict = "Да, статья 221: от пяти до пятнадцати лет со штрафом."
    assert benchmark.compute_metrics(
        item, {"answer": wrong_verdict, "sources": [good_source]}, 2.0
    )["answer_pass"] is False

    no_article_or_doc = "Нет, срок составляет от пяти до пятнадцати лет со штрафом."
    assert benchmark.compute_metrics(
        item, {"answer": no_article_or_doc, "sources": [good_source]}, 2.0
    )["answer_pass"] is False


def test_prompt_norm_question_forbids_template_no():
    item = make_item(
        category="prompt_rules",
        expected_doc="Трудовой кодекс",
        expected_articles=["30"],
        expected_answer_summary="По норме. Нужно письменное согласие работника.",
        must_contain_keywords=["письменн"],
    )
    source = make_source(
        TK,
        "Документ: «Трудовой кодекс Республики Беларусь». Статья 30. Перевод",
    )
    good = benchmark.compute_metrics(
        item,
        {"answer": "Для перевода нужно письменное согласие работника (статья 30 ТК).", "sources": [source]},
        1.0,
    )
    assert good["answer_pass"] is True

    forbidden = benchmark.compute_metrics(
        item,
        {"answer": "Нет. Для перевода нужно письменное согласие работника (статья 30 ТК).", "sources": [source]},
        1.0,
    )
    assert forbidden["verdict_ok"] is False
    assert forbidden["answer_pass"] is False


def test_load_completed_pairs_ignores_corrupt_tail(tmp_path):
    output = tmp_path / "raw.jsonl"
    output.write_text(
        json.dumps({"run": 1, "question_id": 1}) + "\n"
        + json.dumps({"run": 1, "question_id": 2}) + "\n"
        + '{"run": 1, "question_id": 3',  # недописанная строка
        encoding="utf-8",
    )
    pairs = benchmark.load_completed_pairs(output)
    assert pairs == {(1, 1), (1, 2)}


def test_run_benchmark_order_immediate_append_and_resume(tmp_path):
    item1 = make_item(id=1, question="Вопрос 1")
    item2 = make_item(id=2, question="Вопрос 2")
    item3 = make_item(id=3, question="Вопрос 3")
    dataset = [item1, item2, item3]
    output = tmp_path / "raw.jsonl"
    calls: list[str] = []

    def ask_fn(question: str):
        calls.append(question)
        # Строка должна уже быть записана после предыдущего запроса.
        if len(calls) > 1:
            existing = [line for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(existing) == len(calls) - 1
        return 200, {
            "answer": "Нет, только с согласия работника, статья 321.",
            "sources": [
                make_source(
                    TK,
                    "Документ: «Трудовой кодекс Республики Беларусь». Статья 321. Временный перевод",
                )
            ],
        }

    records = benchmark.run_benchmark(
        dataset,
        output,
        runs=2,
        limit=2,
        resume=False,
        ask_fn=ask_fn,
        progress=lambda *args, **kwargs: None,
    )
    assert len(records) == 4
    assert calls == ["Вопрос 1", "Вопрос 2", "Вопрос 1", "Вопрос 2"]
    lines = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [(entry["run"], entry["question_id"]) for entry in lines] == [
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
    ]

    # Имитируем обрыв: удаляем последние две строки (раунд 2) и продолжаем с --resume.
    output.write_text("\n".join(output.read_text(encoding="utf-8").splitlines()[:2]) + "\n", encoding="utf-8")
    calls.clear()
    resumed = benchmark.run_benchmark(
        dataset,
        output,
        runs=2,
        limit=2,
        resume=True,
        ask_fn=ask_fn,
        progress=lambda *args, **kwargs: None,
    )
    assert calls == ["Вопрос 1", "Вопрос 2"]
    assert len(resumed) == 2
    lines = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [(entry["run"], entry["question_id"]) for entry in lines] == [
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
    ]

    # Повторный запуск с --resume ничего не запрашивает и не дублирует.
    calls.clear()
    benchmark.run_benchmark(
        dataset,
        output,
        runs=2,
        limit=2,
        resume=True,
        ask_fn=ask_fn,
        progress=lambda *args, **kwargs: None,
    )
    assert calls == []


def test_resume_with_valid_last_line_without_newline_appends_safely(tmp_path):
    item1 = make_item(id=1, question="Вопрос 1")
    item2 = make_item(id=2, question="Вопрос 2")
    output = tmp_path / "raw.jsonl"
    # Валидная последняя строка без завершающего перевода строки.
    output.write_text(
        json.dumps(
            {"run": 1, "question_id": 1, "question": item1["question"]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    calls = []

    def ask_fn(question: str):
        calls.append(question)
        return 200, {
            "answer": "Нет, только с согласия работника, статья 321.",
            "sources": [
                make_source(
                    TK,
                    "Документ: «Трудовой кодекс Республики Беларусь». Статья 321. Временный перевод",
                )
            ],
        }

    records = benchmark.run_benchmark(
        [item1, item2],
        output,
        runs=1,
        limit=2,
        resume=True,
        ask_fn=ask_fn,
        progress=lambda *args, **kwargs: None,
    )

    assert calls == ["Вопрос 2"]
    assert len(records) == 1
    lines = [line for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
    parsed = [json.loads(line) for line in lines]
    assert [(entry["run"], entry["question_id"]) for entry in parsed] == [(1, 1), (1, 2)]
    # Поля диагностики также лежат на верхнем уровне записи.
    for field in (
        "sentence_count",
        "markdown_violation",
        "verdict_ok",
        "keywords_ok",
        "article_or_doc_mentioned",
    ):
        assert field in records[0]


@pytest.mark.parametrize(
    ("summary", "answer_prefix", "expected_ok"),
    [
        ("Да. Можно.", "Да", True),
        ("Да. Можно.", "Допускается", True),
        ("Да. Можно.", "Разрешено", True),
        ("Да. Можно.", "Нельзя", False),
        ("Да. Можно.", "Не допускается", False),
        ("Да. Можно.", "Нет", False),
        ("Нет. Нельзя.", "Нет", True),
        ("Нет. Нельзя.", "Нельзя", True),
        ("Нет. Нельзя.", "Не допускается", True),
        ("Нет. Нельзя.", "Запрещено", True),
        ("Нет. Нельзя.", "Да", False),
        ("Нет. Нельзя.", "Можно", False),
        ("Нет. Нельзя.", "Разрешается", False),
        ("Нет. Нельзя.", "Согласие требуется", False),
        ("По норме. Нужно согласие.", "Нужно", True),
        ("По норме. Нужно согласие.", "Необходимо", True),
        ("По норме. Нужно согласие.", "Нет, нужно", False),
        ("По норме. Нужно согласие.", "Не допускается", False),
        ("Да. Можно.", "Согласно статье 18, брачный возраст может быть снижен", True),
        ("Нет. Нельзя.", "Согласно статье 31, согласие работника не требуется", True),
        ("Нет. Нельзя.", "Согласно статье 36, причинение вреда не является преступлением", True),
        ("Нет. Нельзя.", "Согласно статье 3.1, действие не является административным правонарушением", True),
        ("Нет. Нельзя.", "Согласно статье 5, такие действия не допускаются", True),
        ("Нет. Нельзя.", "Согласно статье 5, это не предусмотрено", True),
        ("Да. Можно.", "Согласно статье 5, такие действия запрещены", False),
    ],
)
def test_verdict_ok_understands_natural_yes_no_forms(summary, answer_prefix, expected_ok):
    item = make_item(expected_answer_summary=summary)
    source = make_source(
        TK,
        "Документ: «Трудовой кодекс Республики Беларусь». Статья 321. Временный перевод",
    )
    answer = f"{answer_prefix}, статья 321: порядок согласия работника."

    metrics = benchmark.compute_metrics(item, {"answer": answer, "sources": [source]}, 1.0)

    assert metrics["verdict_ok"] is expected_ok
    assert metrics["answer_pass"] is expected_ok


def test_must_not_contain_keywords_fails_answer_pass():
    kobs = "Кодекс Республики Беларусь о браке и семье.docx"
    item = make_item(
        expected_doc="Кодекс о браке и семье",
        expected_articles=["190"],
        expected_answer_summary="По норме. Статья 190 КоБС.",
        must_contain_keywords=["190", "наследи"],
        must_not_contain=["191"],
    )
    source = make_source(
        kobs,
        "Документ: «Кодекс Республики Беларусь о браке и семье». Статья 190. Обязанности ребенка вне семьи",
    )
    good = benchmark.compute_metrics(
        item,
        {"answer": "Статья 190 КоБС обязывает уважать историко-культурное наследие.", "sources": [source]},
        1.0,
    )
    bad = benchmark.compute_metrics(
        item,
        {"answer": "Статья 190 или 191 КоБС обязывает уважать историко-культурное наследие.", "sources": [source]},
        1.0,
    )

    assert good["keywords_ok"] is True
    assert good["answer_pass"] is True
    assert bad["keywords_ok"] is False
    assert bad["answer_pass"] is False


def test_control_question_about_transfer_requires_explicit_article_33_or_321():
    item = make_item(
        expected_doc="Трудовой кодекс",
        expected_articles=["33", "321"],
        expected_answer_summary=(
            "Нет. Перевод в другую местность допускается только с согласия работника."
        ),
        must_contain_keywords=["согласия", "только"],
        require_article_mention=True,
    )
    source = make_source(
        TK,
        "Документ: «Трудовой кодекс Республики Беларусь». Статья 33. Временный перевод",
    )
    doc_only = benchmark.compute_metrics(
        item,
        {
            "answer": "Нет, согласно Трудовому кодексу перевод допускается только с согласия работника.",
            "sources": [source],
        },
        1.0,
    )
    article_30_only = benchmark.compute_metrics(
        item,
        {
            "answer": "Нет, согласно статье 30 Трудового кодекса перевод допускается только с согласия работника.",
            "sources": [source],
        },
        1.0,
    )
    article_33 = benchmark.compute_metrics(
        item,
        {
            "answer": "Нет, статья 33 Трудового кодекса: перевод допускается только с согласия работника.",
            "sources": [source],
        },
        1.0,
    )
    article_321 = benchmark.compute_metrics(
        item,
        {
            "answer": "Нет, статья 321 Трудового кодекса: перевод допускается только с согласия работника.",
            "sources": [source],
        },
        1.0,
    )

    assert doc_only["article_or_doc_mentioned"] is False
    assert doc_only["answer_pass"] is False
    assert article_30_only["article_or_doc_mentioned"] is False
    assert article_30_only["answer_pass"] is False
    assert article_33["article_or_doc_mentioned"] is True
    assert article_33["answer_pass"] is True
    assert article_321["article_or_doc_mentioned"] is True
    assert article_321["answer_pass"] is True


def test_norm_verdict_ignores_inner_negation_but_rejects_negative_lead():
    item = make_item(
        category="homonymy",
        expected_doc="Уголовный кодекс",
        expected_articles=["221"],
        expected_answer_summary="По норме. Статья 221 УК.",
        must_contain_keywords=["221", "штраф"],
    )
    source = make_source(
        UK,
        "Документ: «Уголовный кодекс Республики Беларусь». Статья 221. Изготовление",
    )
    normative = benchmark.compute_metrics(
        item,
        {
            "answer": (
                "Согласно статье 221 Уголовного кодекса, штраф не предусмотрен "
                "за малозначительное деяние."
            ),
            "sources": [source],
        },
        1.0,
    )
    negative_lead = benchmark.compute_metrics(
        item,
        {
            "answer": "Нельзя. Статья 221 Уголовного кодекса: штраф не предусмотрен.",
            "sources": [source],
        },
        1.0,
    )

    assert normative["verdict_ok"] is True
    assert normative["answer_pass"] is True
    assert negative_lead["verdict_ok"] is False
    assert negative_lead["answer_pass"] is False


def test_resume_with_changed_question_text_does_not_reuse_stale_record(tmp_path):
    item = make_item(id=1, question="Новый текст вопроса")
    output = tmp_path / "raw.jsonl"
    output.write_text(
        json.dumps(
            {
                "run": 1,
                "question_id": 1,
                "question": "Старый текст вопроса",
                "answer": "Нет, только с согласия работника, статья 321.",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    calls: list[str] = []

    def ask_fn(question: str):
        calls.append(question)
        return 200, {
            "answer": "Нет, только с согласия работника, статья 321.",
            "sources": [
                make_source(
                    TK,
                    "Документ: «Трудовой кодекс Республики Беларусь». Статья 321. Временный перевод",
                )
            ],
        }

    records = benchmark.run_benchmark(
        [item],
        output,
        runs=1,
        resume=True,
        ask_fn=ask_fn,
        progress=lambda *args, **kwargs: None,
    )

    assert calls == ["Новый текст вопроса"]
    assert len(records) == 1
    lines = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["question"] == "Новый текст вопроса"
    assert (lines[0]["run"], lines[0]["question_id"]) == (1, 1)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data[0].update({"id": "abc"}),
        lambda data: data[1].update({"id": data[0]["id"]}),
        lambda data: data[0].update({"category": "unknown"}),
        lambda data: data[0].update({"expected_answer_summary": "Без маркера"}),
        lambda data: data[0].update({"expected_articles": "321"}),
        lambda data: data[0].update({"must_contain_keywords": "согласия"}),
        lambda data: data[0].update({"expected_doc": ""}),
        lambda data: data[0].update({"question": "   "}),
        lambda data: data[0].update({"must_not_contain": "191"}),
    ],
)
def test_load_dataset_rejects_invalid_items(tmp_path, mutate):
    data = [make_item(id=1), make_item(id=2)]
    mutate(data)
    path = tmp_path / "bad_dataset.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError):
        benchmark.load_dataset(path)
