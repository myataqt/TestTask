from __future__ import annotations

import argparse
import importlib.util
import math
import re
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "docs" / "work_summary.docx"
# Фиксированная метка времени делает пересборку отчёта из одной ревизии
# побайтно воспроизводимой и не зависит от момента запуска скрипта.
REPORT_TIMESTAMP = "2026-12-24T20:00:00Z"
ZIP_TIMESTAMP = (2026, 12, 24, 20, 0, 0)


def _load_summary_module():
    path = Path(__file__).resolve().with_name("summarize_benchmark.py")
    spec = importlib.util.spec_from_file_location("summarize_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _iter_document_paragraphs(document):
    yield from document.paragraphs
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                yield from cell.paragraphs


def compute_document_stats(document) -> dict[str, int]:
    """Считает статистику документа по фактическим абзацам для docProps/app.xml."""
    texts = [paragraph.text for paragraph in _iter_document_paragraphs(document)]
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
    summary.validate_coverage(dataset, records)
    return _compute_metrics(dataset, records, summary)


def _compute_metrics(dataset: list[dict], records: list[dict], summary):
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
    xml = f"""<?xml version='1.0' encoding='UTF-8' standalone='yes'?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>{escape(title)}</dc:title><dc:subject>{escape(subject)}</dc:subject><dc:creator>Разработчик TestTask</dc:creator><cp:keywords>RAG; бенчмарк; pytest; локальные модели</cp:keywords><dc:description>Отчёт сформирован скриптом scripts/build_work_summary.py</dc:description><cp:lastModifiedBy>Разработчик TestTask</cp:lastModifiedBy><cp:revision>1</cp:revision><dcterms:created xsi:type="dcterms:W3CDTF">{REPORT_TIMESTAMP}</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">{REPORT_TIMESTAMP}</dcterms:modified><dc:language>ru-RU</dc:language><cp:category>Отчёт о работе</cp:category></cp:coreProperties>"""
    path.write_text(xml, encoding="utf-8")


def _write_clean_app_xml(path: Path, stats: dict[str, int]) -> None:
    xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"><Application>python-docx</Application><TotalTime>0</TotalTime><DocSecurity>0</DocSecurity><Pages>{stats['Pages']}</Pages><Words>{stats['Words']}</Words><Characters>{stats['Characters']}</Characters><Lines>{stats['Lines']}</Lines><Paragraphs>{stats['Paragraphs']}</Paragraphs><ScaleCrop>false</ScaleCrop><Company></Company><LinksUpToDate>false</LinksUpToDate><CharactersWithSpaces>{stats['CharactersWithSpaces']}</CharactersWithSpaces><SharedDoc>false</SharedDoc><HyperlinksChanged>false</HyperlinksChanged><AppVersion>1.0</AppVersion></Properties>"""
    path.write_text(xml, encoding="utf-8")


def rewrite_docx_metadata(docx_path: Path, stats: dict[str, int], *, title: str, subject: str) -> None:
    """Атомарно переписывает core.xml/app.xml и фиксирует даты ZIP-записей."""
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
                    item.date_time = ZIP_TIMESTAMP
                    if item.filename == "docProps/core.xml":
                        target.writestr(item, core_path.read_bytes())
                    elif item.filename == "docProps/app.xml":
                        target.writestr(item, app_path.read_bytes())
                    else:
                        target.writestr(item, source.read(item.filename))
            tmp_docx.replace(docx_path)
        finally:
            tmp_docx.unlink(missing_ok=True)


def _set_times_properties(r_pr_element, *, size_half_points: int = 28, bold: bool = False) -> None:
    """Применяет оформление отчёта: Times New Roman, цвет 222222, фон FAF9F7."""
    r_fonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        r_fonts.set(qn(attr), "Times New Roman")
    r_pr_element.append(r_fonts)
    if bold:
        r_pr_element.append(OxmlElement("w:b"))
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "222222")
    r_pr_element.append(color)
    for tag in ("w:sz", "w:szCs"):
        size = OxmlElement(tag)
        size.set(qn("w:val"), str(size_half_points))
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


def _set_table_cell(cell, text: str, *, bold: bool = False, width: int | None = None) -> None:
    if width is not None:
        cell.width = Emu(width)
    paragraph = cell.paragraphs[0]
    paragraph.style = paragraph.part.document.styles["Normal"]
    p_pr = paragraph._p.get_or_add_pPr()
    p_rpr = OxmlElement("w:rPr")
    _set_times_properties(p_rpr, size_half_points=20, bold=bold)
    p_pr.append(p_rpr)
    run = paragraph.add_run(text)
    _set_times_properties(
        run._element.get_or_add_rPr(), size_half_points=20, bold=bold
    )


def _add_comparison_table(document, rows: list[tuple[str, str, str, str]]) -> None:
    headers = (
        "Подсистема",
        "Было (первый коммит abf365d)",
        "Стало (последний коммит v2.2)",
        "Где смотреть в коде",
    )
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    widths = (1420000, 1550000, 1550000, 1980000)
    for index, text in enumerate(headers):
        _set_table_cell(
            table.rows[0].cells[index], text, bold=True, width=widths[index]
        )
    for row in rows:
        cells = table.add_row().cells
        for index, text in enumerate(row):
            _set_table_cell(cells[index], text, width=widths[index])


def build_document(
    dataset: list[dict],
    records: list[dict],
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

    _add_styled_paragraph(document, "Отчёт о доработке RAG-системы")
    _add_styled_paragraph(document, "1. Ревизии и сопоставимость метрик")
    _add_styled_paragraph(
        document,
        "Начало работы — первый коммит abf365d (version 1.0): посимвольный чанкер с "
        "перекрытием 100 и отбор 8 кандидатов / 4 источников, без контекстных заголовков и "
        "версии индекса. Финальный коммит — последний HEAD (v2.2): структурный контекстный "
        "чанкер .docx, candidate_k=32, source_n=6, единый системный промпт с учётом условий и "
        "исключений, уточнённая нормализация отказов, единый учёт версии индекса и полный "
        "прогон 50×5. Сравнение «Было — Стало» ведётся между первым и последним коммитом; "
        "количественное сопоставление метрик 50×5 с первым коммитом не приводится, так как в "
        "нём использовался прежний набор вопросов, 5 пунктов которого позднее заменены "
        "контрольными, а инфраструктура бенчмарка отсутствовала.",
    )
    _add_styled_paragraph(
        document,
        "2. Сводная таблица «Было (первый коммит abf365d) → Стало (последний коммит v2.2)»",
    )
    _add_comparison_table(
        document,
        [
            (
                "Парсинг и структурный чанкинг .docx",
                "Посимвольная нарезка до 800 символов с перекрытием 100, без структуры и контекста.",
                "Разбор абзацев и таблиц, оглавление, преамбула и история изменений, заголовки статей, "
                "нарезка по предложениям, контекстный путь документ → раздел → глава → статья.",
                "app/chunking.py: chunk_docx, _parse_units, _build_header, _pack_sentences",
            ),
            (
                "Retrieval и reranking",
                "Косинусный отбор 8 кандидатов, reranker оставляет 4 источника.",
                "Косинусный отбор 32 кандидатов (RAG_CANDIDATE_K), reranker оценивает весь пул, "
                "оставляет до 6 источников (RAG_SOURCE_N) с порогом RAG_RERANKER_MIN_SCORE=0.05.",
                "app/config.py: Settings; app/retrieval.py: Retriever.retrieve",
            ),
            (
                "Генерация и нормализация отказов",
                "Общий промпт; отказ распознавался только по точному совпадению фразы.",
                "Промпт требует учитывать условия, исключения, оговорки и субъектов действия; "
                "контекстные отказы нормализуются в AskService, содержательные отрицательные ответы "
                "сохраняют источники; декодирование детерминировано (temperature=0, seed=42).",
                "app/ask.py: SYSTEM_PROMPT, _is_no_info_answer, AskService.ask; "
                "app/local_models.py: LocalLlamaLLM.generate",
            ),
            (
                "Хранение и миграция индекса SQLite",
                "Без версии индекса и без предупреждения о несовместимых фрагментах.",
                "CURRENT_INDEX_VERSION=2, миграция ALTER TABLE без потери данных, фильтрация старых "
                "чанков в get_all_chunks и count_chunks, флаг needs_reindex в API и баннер в интерфейсе.",
                "app/storage.py: Storage; app/main.py: create_app; app/static/app.js",
            ),
            (
                "Тесты и валидация бенчмарка",
                "Проверок чанкинга, API и метрик не было.",
                "Автотесты pytest (unit и integration), датасет 50×5, пересчёт метрик из сырых "
                "ответов, проверка покрытия, атомарный merge таргетных прогонов и сборка отчётов.",
                "tests/; scripts/benchmark_50x5.py; scripts/summarize_benchmark.py; "
                "scripts/build_work_summary.py",
            ),
        ],
    )
    _add_styled_paragraph(document, "3. Промпт, цитирование и отказы")
    _add_styled_paragraph(
        document,
        "Номер статьи и название кодекса берутся только из контекстного заголовка того "
        "фрагмента, на который опирается ответ. Системный промпт требует строго учитывать "
        "условия, исключения, оговорки и субъектов действия из приведённых фрагментов и не "
        "смешивать разные правовые режимы из разных пунктов. Ответы оцениваются едиными "
        "правилами упоминания статьи или кодекса.",
    )
    _add_styled_paragraph(
        document,
        "Для отсечения нерелевантных фрагментов используется порог RAG_RERANKER_MIN_SCORE "
        "(по умолчанию 0.05); порог настраивается через переменную окружения и проверяется "
        "в диапазоне от 0 до 1. Ответы об отсутствии информации нормализуются в AskService "
        "и возвращаются без источников.",
    )
    _add_styled_paragraph(
        document,
        "Нормализация ответа об отсутствии информации в AskService приводит явные сообщения "
        "об отсутствии сведений в предоставленном контексте к единому тексту отказа с пустым "
        "списком источников. Содержательные отрицательные правовые ответы сохраняются как "
        "обычные ответы с источниками. По провокациям: " + problem_summary + ". "
        "При этом ответ на ID 45 содержателен и корректен: он опирается на статью 9 "
        "Налогового кодекса, где приведён закрытый перечень местных налогов (налог за "
        "владение собаками, курортный сбор, сбор с заготовителей), поэтому метрики "
        "retrieval_hit, top1_hit, verdict_ok и answer_pass равны False только из-за "
        "формального правила бенчмарка для expected_doc=NONE, требующего отказа с пустыми "
        "источниками; keywords_ok и article_or_doc_mentioned при этом равны True. "
        "Ответ на ID 46 обоснован слабее: он утверждает, что вопрос регулируется КоАП, а не "
        "УК, но не называет конкретную статью про управление дроном без шлема и опирается "
        "на найденные статьи о дронах без прямого подтверждения условия про шлем. "
        "Для ID 45 нужно выбрать политику: либо принять валидный отрицательный ответ и "
        "обновить ожидание датасета и правило метрики, либо сохранить требование строгого "
        "отказа; для ID 46 требуется отдельная проверка достаточности найденных норм.",
    )
    _add_styled_paragraph(document, "4. Тесты и результаты бенчмарка")
    _add_styled_paragraph(
        document,
        "Параметры и модели соответствуют коду: chunk_size=800, candidate_k=32 (RAG_CANDIDATE_K), "
        "source_n=6 (RAG_SOURCE_N), RAG_RERANKER_MIN_SCORE=0.05; intfloat/multilingual-e5-small, "
        "BAAI/bge-reranker-v2-m3, Qwen3.5-4B-Q4_K_M.gguf; decoding temperature=0, top_p=1, seed=42.",
    )
    _add_styled_paragraph(
        document,
        "В датасете пять вопросов являются контрольными (ID 6, 12, 25, 31, 32); общие "
        "проценты по 50 вопросам между разными ревизиями несопоставимы. Метрики раздельно "
        "приведены для общих 45 вопросов и 5 контрольных вопросов финального прогона 50×5.",
    )
    metrics_text = (
        f"Общие 45 вопросов (225 записей): Recall@6 — {_format_count(common_stats, 'retrieval_hit')}, "
        f"Top-1 — {_format_count(common_stats, 'top1_hit')}, строгий автотест ответа — "
        f"{_format_count(common_stats, 'answer_pass')}, верный вывод — "
        f"{_format_count(common_stats, 'verdict_ok')}. Новые 5 контрольных вопросов (25 записей): "
        f"Recall@6 — {_format_count(control_stats, 'retrieval_hit')}, Top-1 — "
        f"{_format_count(control_stats, 'top1_hit')}, строгий автотест ответа — "
        f"{_format_count(control_stats, 'answer_pass')}, верный вывод — "
        f"{_format_count(control_stats, 'verdict_ok')}."
    )
    _add_styled_paragraph(document, metrics_text)
    _add_styled_paragraph(
        document,
        f"Полный прогон 50×5 выполнен с нуля на финальной ревизии: "
        f"{len(records)}/250 записей в docs/benchmark_raw_results.jsonl, ошибок выполнения "
        f"запросов — {common_stats['errors'] + control_stats['errors']}. "
        f"По провокациям среди общих 45 вопросов: {problem_summary}; содержательный "
        f"ответ на ID 45 опирается на статью 9 Налогового кодекса, а ответ на ID 46 — "
        f"более слабый вывод без конкретной статьи про шлем (подробнее в разделе 3). "
        f"Модульные тесты pytest проверяют структуру чанкинга, контекстные заголовки, логику "
        f"поиска, нормализацию отказов, API и расчёт метрик и не заменяют оценку качества "
        f"моделей e5, reranker и LLM.",
    )
    return document


def build_summary(
    output_path: Path = DEFAULT_OUTPUT,
) -> Path:
    summary = _load_summary_module()
    dataset = summary.load_dataset()
    records = summary.load_records()
    document = build_document(dataset, records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)
    stats = compute_document_stats(document)
    rewrite_docx_metadata(
        output_path,
        stats,
        title="Отчёт о доработке RAG-системы",
        subject="Итоги доработки и результаты полного бенчмарка 50×5",
    )
    return output_path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Пересобрать docs/work_summary.docx с нуля.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    output = build_summary(Path(args.output))
    print(f"Документ пересобран: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
