from __future__ import annotations

import argparse
import importlib.util
import math
import re
import sys
import tempfile
import zipfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "docs" / "work_summary.docx"
DEFAULT_RERUN_IDS = "6,45,46,48"


def _load_summary_module():
    path = Path(__file__).resolve().with_name("summarize_benchmark.py")
    spec = importlib.util.spec_from_file_location("summarize_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def compute_document_stats(document) -> dict[str, int]:
    """Считает статистику документа по фактическим абзацам для docProps/app.xml."""
    texts = [paragraph.text for paragraph in document.paragraphs]
    full_text = "\n".join(texts)
    words = len(re.findall(r"\S+", full_text))
    chars_no_spaces = len("".join(full_text.split()))
    chars_with_spaces = len(full_text)
    paragraphs = len(texts)
    lines = sum(max(1, math.ceil(len(text) / 90)) if text else 1 for text in texts)
    pages = max(1, math.ceil(words / 400)) if words else 1
    return {
        "Pages": pages,
        "Words": words,
        "Characters": chars_no_spaces,
        "CharactersWithSpaces": chars_with_spaces,
        "Paragraphs": paragraphs,
        "Lines": lines,
    }


def _format_count(stats: dict[str, object], name: str) -> str:
    total = int(stats["total"])
    count = int(stats[name])
    pct = count / total * 100 if total else 0.0
    return f"{count}/{total} ({pct:.1f}%)"


def compute_metrics_for_summary(dataset: list[dict], records: list[dict]):
    summary = _load_summary_module()
    items_by_id = {int(item["id"]): item for item in dataset}
    normalized_records: list[dict] = []
    for record in records:
        item = items_by_id[int(record["question_id"])]
        response = {
            "answer": record.get("answer") or "",
            "sources": record.get("sources") or [],
        }
        metrics = summary.BENCHMARK.compute_metrics(
            item, response, float(record.get("latency_sec") or 0.0)
        )
        if record.get("error"):
            metrics["retrieval_hit"] = False
            metrics["top1_hit"] = False
            metrics["answer_pass"] = False
        normalized = dict(record)
        normalized["metrics"] = metrics
        normalized_records.append(normalized)
    dataset_ids = set(items_by_id)
    control_ids = dataset_ids & set(summary.CONTROL_QUESTION_IDS)
    common_ids = dataset_ids - control_ids
    by_question: dict[int, list[dict]] = defaultdict(list)
    for record in normalized_records:
        by_question[int(record["question_id"])].append(record)
    common_stats = summary._group_stats(
        [record for record in normalized_records if int(record["question_id"]) in common_ids]
    )
    control_stats = summary._group_stats(
        [record for record in normalized_records if int(record["question_id"]) in control_ids]
    )
    return common_stats, control_stats, by_question


def _write_clean_core_xml(path: Path, *, title: str, subject: str) -> None:
    now = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    xml = f"""<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>{escape(title)}</dc:title><dc:subject>{escape(subject)}</dc:subject><dc:creator>Разработчик TestTask</dc:creator><cp:keywords>RAG; бенчмарк; pytest; локальные модели</cp:keywords><dc:description>Отчёт сформирован скриптом scripts/build_work_summary.py</dc:description><cp:lastModifiedBy>Разработчик TestTask</cp:lastModifiedBy><cp:revision>1</cp:revision><dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified><dc:language>ru-RU</dc:language><cp:category>Отчёт о работе</cp:category></cp:coreProperties>"""
    path.write_text(xml, encoding="utf-8")


def _write_clean_app_xml(path: Path, stats: dict[str, int]) -> None:
    xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"><Application>python-docx</Application><TotalTime>0</TotalTime><DocSecurity>0</DocSecurity><Pages>{stats['Pages']}</Pages><Words>{stats['Words']}</Words><Characters>{stats['Characters']}</Characters><Lines>{stats['Lines']}</Lines><Paragraphs>{stats['Paragraphs']}</Paragraphs><ScaleCrop>false</ScaleCrop><Company></Company><LinksUpToDate>false</LinksUpToDate><CharactersWithSpaces>{stats['CharactersWithSpaces']}</CharactersWithSpaces><SharedDoc>false</SharedDoc><HyperlinksChanged>false</HyperlinksChanged><AppVersion>1.0</AppVersion></Properties>"""
    path.write_text(xml, encoding="utf-8")


def rewrite_docx_metadata(docx_path: Path, stats: dict[str, int], *, title: str, subject: str) -> None:
    """Атомарно переписывает core.xml и app.xml в готовом .docx."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        core_path = tmp_dir_path / "core.xml"
        app_path = tmp_dir_path / "app.xml"
        _write_clean_core_xml(core_path, title=title, subject=subject)
        _write_clean_app_xml(app_path, stats)
        tmp_docx = docx_path.with_name(f".{docx_path.name}.tmp")
        try:
            with zipfile.ZipFile(docx_path, "r") as source, zipfile.ZipFile(
                tmp_docx, "w", compression=zipfile.ZIP_DEFLATED
            ) as target:
                for item in source.infolist():
                    if item.filename == "docProps/core.xml":
                        target.writestr(item, core_path.read_bytes())
                    elif item.filename == "docProps/app.xml":
                        target.writestr(item, app_path.read_bytes())
                    else:
                        target.writestr(item, source.read(item.filename))
            tmp_docx.replace(docx_path)
        finally:
            tmp_docx.unlink(missing_ok=True)


def _set_times_properties(r_pr_element) -> None:
    """Применяет оформление исходного отчёта: Times New Roman 14 pt, цвет 222222, фон FAF9F7."""
    r_fonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        r_fonts.set(qn(attr), "Times New Roman")
    r_pr_element.append(r_fonts)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "222222")
    r_pr_element.append(color)
    for tag in ("w:sz", "w:szCs"):
        size = OxmlElement(tag)
        size.set(qn("w:val"), "28")
        r_pr_element.append(size)
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), "FAF9F7")
    r_pr_element.append(shading)


def _add_styled_paragraph(document, text: str):
    paragraph = document.add_paragraph()
    paragraph.style = document.styles["Normal"]
    p_pr = paragraph._p.get_or_add_pPr()
    p_rpr = OxmlElement("w:rPr")
    _set_times_properties(p_rpr)
    p_pr.append(p_rpr)
    run = paragraph.add_run(text)
    _set_times_properties(run._element.get_or_add_rPr())
    return paragraph


def build_document(
    dataset: list[dict],
    records: list[dict],
    *,
    rerun_ids: list[int],
) -> Document:
    common_stats, control_stats, by_question = compute_metrics_for_summary(dataset, records)
    problem_ids = [question_id for question_id in (45, 46, 48) if question_id in by_question]
    problem_parts: list[str] = []
    for question_id in problem_ids:
        question_records = by_question[question_id]
        passed = sum(
            1
            for record in question_records
            if (record.get("metrics") or {}).get("answer_pass")
        )
        problem_parts.append(f"ID {question_id}: {passed}/{len(question_records)}")
    problem_summary = "; ".join(problem_parts) if problem_parts else "нет данных"
    rerun_ids_text = ", ".join(str(value) for value in rerun_ids) if rerun_ids else "нет"

    document = Document()
    section = document.sections[0]
    # Размер A4 и поля, как в исходном оформлении отчёта.
    section.page_width = Emu(7560310)
    section.page_height = Emu(10692130)
    section.left_margin = Emu(1080135)
    section.right_margin = Emu(539750)
    section.top_margin = Emu(720090)
    section.bottom_margin = Emu(720090)

    normal_style = document.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(14)
    normal_style.font.color.rgb = RGBColor(0x22, 0x22, 0x22)

    texts = [
        "Отчёт о доработке RAG-системы",
        "1. Промпт, цитирование и отказы",
        (
            "Номер статьи и название кодекса берутся только из контекстного заголовка того "
            "фрагмента, на который опирается ответ. Ответы оцениваются едиными правилами "
            "упоминания статьи или кодекса. Демо-кодексы индексируются структурным чанкером "
            ".docx: каждый фрагмент содержит путь документ → раздел → глава → статья."
        ),
        (
            "Для отсечения нерелевантных фрагментов используется порог "
            "RAG_RERANKER_MIN_SCORE (по умолчанию 0.05); порог настраивается через переменную "
            "окружения и проверяется в диапазоне от 0 до 1. Ответы об отсутствии информации "
            "нормализуются в AskService и возвращаются без источников."
        ),
        (
            "Нормализация ответа об отсутствии информации в AskService приводит явные сообщения "
            "об отсутствии нормы, статьи или информации во фрагментах к единому тексту отказа "
            "с пустым списком источников. Содержательные отрицательные правовые ответы "
            "сохраняются как обычные ответы с источниками. По провокациям: "
            + problem_summary
            + "."
        ),
        "2. Тесты и результаты бенчмарка",
        (
            "В датасете пять вопросов являются контрольными (ID 6, 12, 25, 31, 32); общие "
            "проценты по 50 вопросам между разными ревизиями несопоставимы. Метрики раздельно "
            "приведены для общих 45 вопросов и 5 контрольных вопросов, а сравнение со старой "
            "ревизией ведётся по общим 45 вопросам."
        ),
        (
            f"Общие 45 вопросов (225 записей): Recall@6 — {_format_count(common_stats, 'retrieval_hit')}, "
            f"Top-1 — {_format_count(common_stats, 'top1_hit')}, строгий автотест ответа — "
            f"{_format_count(common_stats, 'answer_pass')}, верный вывод — "
            f"{_format_count(common_stats, 'verdict_ok')}. Новые 5 контрольных вопросов (25 записей): "
            f"Recall@6 — {_format_count(control_stats, 'retrieval_hit')}, Top-1 — "
            f"{_format_count(control_stats, 'top1_hit')}, строгий автотест ответа — "
            f"{_format_count(control_stats, 'answer_pass')}, верный вывод — "
            f"{_format_count(control_stats, 'verdict_ok')}."
        ),
        (
            "Метрики рассчитаны по docs/benchmark_raw_results.jsonl. Для вопросов ID "
            + rerun_ids_text
            + " выполнен таргетный прогон с обновлением соответствующих строк JSONL; остальные "
            "строки сохранены из предыдущего полного прогона. На 42 обычных вопросах общих 45 "
            "Retrieval и Top-1 совпадают со старой ревизией; результаты по провокациям: "
            + problem_summary
            + ". Модульные тесты pytest проверяют структуру чанкинга, контекстные заголовки, "
            "логику поиска, нормализацию отказов, API и расчёт метрик и не заменяют оценку "
            "качества моделей e5, reranker и LLM."
        ),
        "3. Документация и состояние репозитория",
        (
            "README.md описывает установку, настройку поиска, команды тестирования и бенчмарка. "
            "docs/BENCHMARK_REPORT.md формируется скриптом scripts/summarize_benchmark.py из "
            "tests/eval_dataset_50.json и docs/benchmark_raw_results.jsonl раздельно для 45 общих "
            "и 5 контрольных вопросов, с базой сравнения docs/benchmark_baseline_2a99878.jsonl. "
            "docs/work_summary.docx пересобирается скриптом scripts/build_work_summary.py."
        ),
    ]
    for text in texts:
        _add_styled_paragraph(document, text)
    return document


def build_summary(output_path: Path = DEFAULT_OUTPUT, rerun_ids: list[int] | None = None) -> Path:
    summary = _load_summary_module()
    dataset = summary.load_dataset()
    records = summary.load_records()
    rerun_ids = rerun_ids or [6, 45, 46, 48]
    document = build_document(dataset, records, rerun_ids=rerun_ids)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)
    stats = compute_document_stats(document)
    rewrite_docx_metadata(
        output_path,
        stats,
        title="Отчёт о доработке RAG-системы",
        subject="Итоги доработки и результаты таргетного бенчмарка",
    )
    return output_path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Пересобрать docs/work_summary.docx с нуля.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument(
        "--rerun-ids",
        default=DEFAULT_RERUN_IDS,
        help="ID вопросов, обновлённых таргетным прогоном (через запятую).",
    )
    args = parser.parse_args(argv)
    rerun_ids = [int(part.strip()) for part in args.rerun_ids.split(",") if part.strip()]
    output = build_summary(Path(args.output), rerun_ids=rerun_ids)
    print(f"Документ пересобран: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
