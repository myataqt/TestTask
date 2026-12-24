from __future__ import annotations

import importlib.util
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = ROOT / "docs" / "work_summary.docx"
SCRIPT_PATH = ROOT / "scripts" / "build_work_summary.py"


def _load_builder():
    assert SCRIPT_PATH.is_file(), f"Нет скрипта сборки отчёта: {SCRIPT_PATH}"
    spec = importlib.util.spec_from_file_location("build_work_summary", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _xml_text_by_tag(xml_bytes: bytes, namespace: str) -> dict[str, str]:
    root = ET.fromstring(xml_bytes)
    result: dict[str, str] = {}
    for child in root:
        tag = child.tag.split("}", 1)[-1]
        result[tag] = child.text or ""
    return result


def test_work_summary_metadata_is_clean_and_consistent_with_content():
    builder = _load_builder()
    assert DOCX_PATH.is_file(), "Нет docs/work_summary.docx"
    with zipfile.ZipFile(DOCX_PATH) as archive:
        core_bytes = archive.read("docProps/core.xml")
        app_bytes = archive.read("docProps/app.xml")
        names = set(archive.namelist())
    assert "docProps/core.xml" in names
    assert "docProps/app.xml" in names

    core = _xml_text_by_tag(core_bytes, "")
    app = _xml_text_by_tag(app_bytes, "")
    document = Document(DOCX_PATH)
    stats = builder.compute_document_stats(document)

    assert core.get("title") == "Отчёт о доработке RAG-системы"
    assert core.get("creator")
    assert core.get("lastModifiedBy")
    assert core.get("language") == "ru-RU"
    assert core.get("created") and core.get("modified")
    assert app.get("Pages") == str(stats["Pages"])
    assert app.get("Words") == str(stats["Words"])
    assert app.get("Characters") == str(stats["Characters"])
    assert app.get("CharactersWithSpaces") == str(stats["CharactersWithSpaces"])
    assert app.get("Paragraphs") == str(stats["Paragraphs"])
    assert app.get("Lines") == str(stats["Lines"])
    assert int(app["Words"]) == stats["Words"] > 200
    assert int(app["Paragraphs"]) == stats["Paragraphs"] == len(document.paragraphs)


def test_work_summary_formatting_matches_source_report_style():
    document = Document(DOCX_PATH)
    section = document.sections[0]
    assert section.page_width == 7560310
    assert section.page_height == 10692130
    assert section.left_margin == 1080135
    assert section.right_margin == 539750
    assert section.top_margin == 720090
    assert section.bottom_margin == 720090
    assert len(document.paragraphs) == 11
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    for paragraph in document.paragraphs:
        assert paragraph.style.name == "Normal"
        assert paragraph.text.strip()
        for run in paragraph.runs:
            assert run.font.name == "Times New Roman"
            assert run.font.size is not None and run.font.size.pt == 14
            assert run.font.color.rgb is not None
            assert str(run.font.color.rgb).upper() == "222222"
            shd = run._element.find(".//w:shd", ns)
            assert shd is not None and shd.get("{%s}fill" % ns["w"]) == "FAF9F7"


def test_work_summary_describes_dataset_split_and_test_limitations():
    document = Document(DOCX_PATH)
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    lowered = text.casefold()

    assert "общие 45 вопросов" in lowered
    assert "5 контрольных вопросов" in lowered
    assert "pytest" in lowered
    assert "reranker" in lowered
    assert "benchmark_raw_results.jsonl" in lowered
