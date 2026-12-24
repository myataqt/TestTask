from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph


class DocumentExtractionError(ValueError):
    """Ошибка чтения .docx, текст которой можно показать пользователю."""


_ARTICLE_RE = re.compile(r"^Статья\s+(\d+(?:[.\-]\d+)*)\.\s*(.+)$")
_SECTION_RE = re.compile(r"^(?:РАЗДЕЛ|Раздел)\s+([IVXLCDM]+|\d+)[.\s]*(.*)$")
_SUBSECTION_RE = re.compile(r"^(?:ПОДРАЗДЕЛ|Подраздел)\s+(\d+)[.\s]*(.*)$")
_CHAPTER_RE = re.compile(r"^(?:ГЛАВА|Глава)\s+(\d+)[.\s]*(.*)$")
_PARAGRAPH_SIGN_RE = re.compile(r"^§\s*\d+")
_PART_RE = re.compile(r"^(ОБЩАЯ\s+ЧАСТЬ|ОСОБЕННАЯ\s+ЧАСТЬ)$", re.IGNORECASE)
_TOC_TITLES = {"СОДЕРЖАНИЕ", "ОГЛАВЛЕНИЕ"}
# Короткий нумерованный подзаголовок без знаков конца предложения («1. Общие положения»).
_SUBHEADING_RE = re.compile(r"^\d+\.\s+[А-ЯЁ][^.;:!?–-]{0,200}$")


def _normalize_block(text: str) -> str:
    # Убираем лишние пробелы и переносы строк, чтобы текст занимал предсказуемое место.
    return " ".join(text.split())


@dataclass(frozen=True)
class _Block:
    text: str
    heading_style: bool = False
    bold: bool = False
    is_table: bool = False


def _extract_blocks(document) -> list[_Block]:
    """Возвращает абзацы и ячейки таблиц .docx в порядке документа."""
    blocks: list[_Block] = []
    # Идём по элементам тела документа по порядку: так абзацы и таблицы не перемешиваются.
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = Paragraph(child, document)
            text = _normalize_block(paragraph.text)
            if not text:
                continue
            style_name = ""
            try:
                if paragraph.style is not None and paragraph.style.name:
                    style_name = str(paragraph.style.name).strip().lower()
            except Exception:
                style_name = ""
            heading_style = style_name.startswith(("heading", "заголовок"))
            runs = [run for run in paragraph.runs if run.text.strip()]
            bold = bool(runs) and all(bool(run.bold) for run in runs) and len(text) <= 200
            blocks.append(
                _Block(text=text, heading_style=heading_style, bold=bold, is_table=False)
            )
        elif child.tag == qn("w:tbl"):
            table = Table(child, document)
            for row in table.rows:
                for cell in row.cells:
                    text = _normalize_block(cell.text)
                    if text:
                        blocks.append(_Block(text=text, is_table=True))
    return blocks


def _canonical_heading_kind(text: str) -> str | None:
    if _ARTICLE_RE.match(text):
        return "article"
    if _SECTION_RE.match(text):
        return "section"
    if _SUBSECTION_RE.match(text):
        return "subsection"
    if _CHAPTER_RE.match(text):
        return "chapter"
    if _PARAGRAPH_SIGN_RE.match(text):
        return "paragraph_sign"
    if _PART_RE.match(text):
        return "part"
    return None


def _heading_kind(block: _Block) -> str | None:
    canonical = _canonical_heading_kind(block.text)
    if canonical is not None:
        return canonical
    if not (block.heading_style or block.bold):
        return None
    lowered = block.text.strip().lower()
    if lowered.startswith(("содержание", "оглавление")):
        return None
    if lowered.startswith(("глава ", "глава\t")):
        return "chapter"
    if lowered.startswith(("раздел ", "раздел\t")):
        return "section"
    if lowered.startswith(("подраздел ", "подраздел\t")):
        return "subsection"
    # Прочие жирные/стилевые абзацы (например, «1. Общие положения» в ГК) — не глава:
    # не перезаписываем ими контекст главы.
    return None


def _is_structural_heading(block: _Block) -> bool:
    return _heading_kind(block) is not None


def _is_toc_marker(text: str) -> bool:
    return text.strip().rstrip(".:").upper() in _TOC_TITLES


def _next_non_empty(blocks: list[_Block], index: int) -> int | None:
    for position in range(index + 1, len(blocks)):
        if blocks[position].text.strip():
            return position
    return None


def _is_article_with_body(blocks: list[_Block], index: int) -> bool:
    if not _ARTICLE_RE.match(blocks[index].text):
        return False
    following = _next_non_empty(blocks, index)
    if following is None:
        return False
    return not _is_structural_heading(blocks[following])


def _find_body_start(blocks: list[_Block], start: int, toc_index: int) -> int:
    """Ищет начало основной части после оглавления.

    В оглавлении заголовки статей идут подряд и за ними следуют только другие
    заголовки. В основной части после заголовка статьи идёт обычный текст нормы,
    поэтому первая статья, за которой стоит содержательный абзац, и есть начало
    тела документа. От неё назад добираем ближайшие заголовки части/раздела/главы.
    """
    article_index: int | None = None
    for index in range(toc_index + 1, len(blocks)):
        if _is_article_with_body(blocks, index):
            article_index = index
            break

    if article_index is None:
        # Оглавление есть, но статей с текстом не нашлось — пропускаем строки-заголовки.
        index = toc_index + 1
        while index < len(blocks) and _is_structural_heading(blocks[index]):
            index += 1
        return index

    body_start = article_index
    seen_section = False
    seen_part = False
    index = article_index - 1
    while index > toc_index:
        kind = _heading_kind(blocks[index])
        if kind is None or kind == "article":
            break
        if kind == "section":
            if seen_section:
                break
            seen_section = True
        elif kind == "part":
            if seen_part:
                break
            seen_part = True
        body_start = index
        index -= 1
    return body_start


def _split_sentences(paragraphs: list[str]) -> list[str]:
    """Делит абзацы на предложения, сохраняя текст без потерь."""
    sentences: list[str] = []
    boundary = re.compile(r"(?<=[.!?…])\s+(?=[«\"(]?[А-ЯЁA-Z0-9])")
    for paragraph in paragraphs:
        normalized = _normalize_block(paragraph)
        if not normalized:
            continue
        start = 0
        for match in boundary.finditer(normalized):
            sentence = normalized[start : match.start()].strip()
            # «1. Изготовление...» — это нумерация пункта, а не конец предложения.
            if sentence.rstrip(".").isdigit():
                continue
            if sentence:
                sentences.append(sentence)
            start = match.end()
        tail = normalized[start:].strip()
        if tail:
            sentences.append(tail)
    return sentences


def _split_long_sentence(sentence: str, chunk_size: int) -> list[str]:
    """Режет слишком длинное предложение по словам, не разрезая сами слова."""
    if len(sentence) <= chunk_size:
        return [sentence]
    pieces: list[str] = []
    current = ""
    for word in sentence.split(" "):
        if not word:
            continue
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= chunk_size:
            current = f"{current} {word}"
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def _pack_sentences(paragraphs: list[str], chunk_size: int) -> list[str]:
    sentences: list[str] = []
    for sentence in _split_sentences(paragraphs):
        sentences.extend(_split_long_sentence(sentence, chunk_size))
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_length = 0
    for sentence in sentences:
        added_length = len(sentence) if not current else len(sentence) + 1
        if current and current_length + added_length > chunk_size:
            chunks.append("\n".join(current))
            current = [sentence]
            current_length = len(sentence)
        else:
            current.append(sentence)
            current_length += added_length
    if current:
        chunks.append("\n".join(current))
    return chunks


@dataclass
class _Unit:
    section: str | None = None
    subsection: str | None = None
    part: str | None = None
    chapter: str | None = None
    article: str | None = None
    paragraphs: list[_Block] = field(default_factory=list)


def _build_header(
    document_title: str,
    unit: _Unit,
    *,
    part_index: int | None = None,
    part_total: int | None = None,
) -> str:
    parts = [f"Документ: «{document_title}»"]
    if unit.section:
        parts.append(f"Раздел: {unit.section}")
    if unit.subsection:
        parts.append(f"Подраздел: {unit.subsection}")
    if unit.part:
        parts.append(f"Часть кодекса: {unit.part}")
    if unit.chapter:
        parts.append(f"Глава: {unit.chapter}")
    if unit.article:
        parts.append(unit.article)
    if part_total and part_total > 1 and part_index is not None:
        parts.append(f"Часть {part_index} из {part_total}")
    return ". ".join(parts)


def _parse_units(blocks: list[_Block]) -> list[_Unit]:
    units: list[_Unit] = []
    context = _Unit()
    current: _Unit | None = None

    def flush() -> None:
        nonlocal current
        if current is not None and current.paragraphs:
            if current.article is not None:
                # Текст внутри статьи не отбрасываем никогда: даже короткий нумерованный
                # абзац без точки в конце может быть нормой права.
                units.append(current)
            else:
                subsection_context = (current.subsection or "").startswith("§")
                is_subheading_only = all(
                    _SUBHEADING_RE.match(block.text)
                    and (block.bold or block.heading_style or subsection_context)
                    for block in current.paragraphs
                )
                # Пропускаем только структурные подзаголовки без текста нормы
                # (например, «1. Общие положения» после «§ 2» или выделенные жирным).
                if not is_subheading_only:
                    units.append(current)
        current = None

    def start_unit(article: str | None = None) -> _Unit:
        return _Unit(
            section=context.section,
            subsection=context.subsection,
            part=context.part,
            chapter=context.chapter,
            article=article,
        )

    for block in blocks:
        text = block.text
        kind = _heading_kind(block)
        if kind == "section":
            flush()
            context.section = text
            context.subsection = None
            context.chapter = None
            context.article = None
            continue
        if kind == "subsection":
            flush()
            context.subsection = text
            context.chapter = None
            context.article = None
            continue
        if kind == "paragraph_sign":
            # «§ N. ...» — подзаголовок внутри главы. Он не должен разрывать статью
            # и не должен приписывать последующий текст предыдущей статье.
            flush()
            context.subsection = text
            context.article = None
            continue
        if kind == "part":
            flush()
            context.part = text
            context.section = None
            context.subsection = None
            context.chapter = None
            context.article = None
            continue
        if kind == "chapter":
            flush()
            context.chapter = text
            context.article = None
            continue
        if kind == "article":
            flush()
            context.article = text
            current = start_unit(article=text)
            continue

        # Обычный текст (абзац или ячейка таблицы).
        if current is None:
            current = start_unit(article=None)
            # Сохраняем актуальный контекст на случай, если заголовки уже были.
            current.section = context.section
            current.subsection = context.subsection
            current.part = context.part
            current.chapter = context.chapter
            current.article = context.article
        current.paragraphs.append(block)

    flush()
    return units


def _document_title(blocks: list[_Block], fallback: str | None) -> tuple[str, int]:
    # Названием считаем только первый обычный абзац и только если в документе
    # есть что-то ещё: одиночный абзац или таблица не должны «съедаться» как title.
    if len(blocks) >= 2:
        first = blocks[0]
        if (
            not first.is_table
            and not _is_structural_heading(first)
            and not _is_toc_marker(first.text)
            and not first.heading_style
        ):
            return first.text, 1
    if fallback:
        return fallback, 0
    return "Документ", 0


def chunk_docx(
    data: bytes,
    *,
    chunk_size: int = 800,
    filename: str | None = None,
) -> list[str]:
    """Извлекает структуру .docx и возвращает контекстные фрагменты по предложениям.

    Каждый фрагмент начинается с контекстного заголовка (документ, раздел,
    подраздел, глава, статья, часть), затем идёт текст фрагмента. Границы
    фрагментов не пересекают границы статей и проходят по предложениям.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size должен быть положительным")
    if not data:
        raise DocumentExtractionError("Файл пустой.")
    try:
        document = Document(io.BytesIO(data))
        blocks = _extract_blocks(document)
    except Exception as exc:
        raise DocumentExtractionError(
            "Не удалось прочитать документ .docx. Убедитесь, что файл не повреждён."
        ) from exc

    if not blocks:
        raise DocumentExtractionError("Не удалось извлечь текст из документа .docx.")

    fallback_title = None
    if filename:
        fallback_title = filename.rsplit(".", 1)[0] if "." in filename else filename
    title, content_start = _document_title(blocks, fallback_title)

    toc_index: int | None = None
    for index in range(content_start, len(blocks)):
        if _is_toc_marker(blocks[index].text):
            toc_index = index
            break

    if toc_index is not None:
        body_start = _find_body_start(blocks, content_start, toc_index)
    else:
        body_start = content_start

    units = _parse_units(blocks[body_start:])
    result: list[str] = []
    for unit in units:
        pieces = _pack_sentences([block.text for block in unit.paragraphs], chunk_size)
        for part_index, piece in enumerate(pieces, start=1):
            header = _build_header(
                title,
                unit,
                part_index=part_index if len(pieces) > 1 else None,
                part_total=len(pieces) if len(pieces) > 1 else None,
            )
            result.append(f"{header}\n{piece}")
    if not result:
        raise DocumentExtractionError("Не удалось извлечь текст из документа .docx.")
    return result


def extract_docx_text(data: bytes) -> str:
    """Достаёт текст из абзацев и таблиц .docx в порядке документа (без оглавления)."""
    if not data:
        raise DocumentExtractionError("Файл пустой.")
    try:
        document = Document(io.BytesIO(data))
    except Exception as exc:
        raise DocumentExtractionError(
            "Не удалось прочитать документ .docx. Убедитесь, что файл не повреждён."
        ) from exc

    blocks = _extract_blocks(document)
    if not blocks:
        raise DocumentExtractionError("Не удалось извлечь текст из документа .docx.")

    _, content_start = _document_title(blocks, None)
    toc_index: int | None = None
    for index in range(content_start, len(blocks)):
        if _is_toc_marker(blocks[index].text):
            toc_index = index
            break
    body_start = (
        _find_body_start(blocks, content_start, toc_index)
        if toc_index is not None
        else content_start
    )
    body = [block.text for block in blocks[body_start:]]
    if not body:
        body = [block.text for block in blocks]
    return "\n".join(body)


def _is_word_start(text: str, index: int) -> bool:
    return text[index] != " " and (index == 0 or text[index - 1] == " ")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Старая функция посимвольного чанкования (оставлена для совместимости).

    Индексация документов использует :func:`chunk_docx`.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size должен быть положительным")
    if overlap <= 0 or overlap >= chunk_size:
        raise ValueError("overlap должен быть больше 0 и меньше chunk_size")

    normalized = _normalize_block(text)
    if not normalized:
        return []
    length = len(normalized)
    if length <= chunk_size:
        return [normalized]

    overlap_low = max(1, overlap - 20)
    overlap_high = min(chunk_size - 1, overlap + 20)

    chunks: list[str] = []
    start = 0
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            space = normalized.rfind(" ", start + 1, end + 1)
            if space > start:
                end = space

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break

        desired = end - overlap
        low = max(start + 1, end - overlap_high)
        high = max(low, end - overlap_low)
        candidates = [
            index
            for index in range(low, min(high, length - 1) + 1)
            if _is_word_start(normalized, index)
        ]
        if candidates:
            next_start = min(candidates, key=lambda index: (abs(index - desired), index))
        else:
            next_start = min(max(desired, low), high)
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks
