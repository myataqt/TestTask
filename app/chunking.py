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
_STYLED_ARTICLE_RE = re.compile(r"^Статья\s+(\d+(?:[.\-]\d+)*)\b\.?(?:\s+(.+))?$")
_SECTION_RE = re.compile(r"^(?:РАЗДЕЛ|Раздел)\s+([IVXLCDM]+|\d+)[.\s]*(.*)$")
_SUBSECTION_RE = re.compile(r"^(?:ПОДРАЗДЕЛ|Подраздел)\s+(\d+)[.\s]*(.*)$")
_CHAPTER_RE = re.compile(r"^(?:ГЛАВА|Глава)\s+(\d+)[.\s]*(.*)$")
_PARAGRAPH_SIGN_RE = re.compile(r"^§\s*\d+")
_PART_RE = re.compile(r"^(ОБЩАЯ\s+ЧАСТЬ|ОСОБЕННАЯ\s+ЧАСТЬ)$", re.IGNORECASE)
_TOC_TITLES = {"СОДЕРЖАНИЕ", "ОГЛАВЛЕНИЕ"}
# Короткий нумерованный подзаголовок без знаков конца предложения («1. Общие положения»).
_SUBHEADING_RE = re.compile(r"^\d+\.\s+[А-ЯЁ][^.;:!?–-]{0,200}$")
# Служебные маркеры официальной преамбулы/истории изменений (не нормы права).
_SERVICE_PREAMBLE_MARKERS = (
    "изменения и дополнения",
    "принят палатой представителей",
    "одобрен советом республики",
)
_PAGE_NUMBER_RE = re.compile(r"^\d{1,4}$")
_TOC_LEADER_RE = re.compile(r"(?:[.…·]{2,}|\s)\s*\d{1,4}\s*$")
# Признаки нормативного текста: сказуемые, обязанности, запреты и правила.
# Нужны, чтобы первый абзац нормы без точки в конце не был принят за заголовок документа.
_NORMATIVE_TEXT_RE = re.compile(
    r"\b(?:"
    r"обязан(?:а|о|ы)?|долж(?:ен|на|но|ны)|вправе|"
    r"име(?:ет|ют)\s+право|не\s+вправе|"
    r"не\s+допуска(?:ется|ются)|допуска(?:ется|ются)|"
    r"запрещ(?:ается|аются|ено|ены)|разреш(?:ается|аются|ено|ены)|"
    r"устанавлива(?:ет|ют|ется|ются)|регулиру(?:ет|ют|ется|ются)|"
    r"определя(?:ет|ют|ется|ются)|призна(?:ет|ёт|ется|ётся|ют|ются)|"
    r"счита(?:ет|ется|ются)|наступа(?:ет|ют)|влеч(?:ет|ёт|ут)|"
    r"прекраща(?:ет|ется|ются)|освобожда(?:ет|ется|ются)|"
    r"требу(?:ет|ется|ются)|предусмотр(?:ено|ена|ены)|"
    r"обязыва(?:ет|ют)|гарантиру(?:ет|ют)|обеспечива(?:ет|ют)|"
    r"осуществля(?:ет|ется|ются)|производи(?:т|тся)|"
    r"ввод(?:ит|ится|ятся)|распространя(?:ет|ется|ются)|"
    r"каса(?:ется|ются)|действу(?:ет|ют)"
    r")\b",
    re.IGNORECASE,
)
# Сокращения и инициалы, после которых точка не завершает предложение.
_ABBREVIATION_END_RE = re.compile(
    r"(?:^|[^А-ЯЁа-яёA-Za-z])(?:"
    r"ст|ч|п|пп|подп|гл|абз|разд|прил|ред|изм|доп|см|ср|др|пр|т|е|д|и|о|№"
    r")\.$",
    re.IGNORECASE,
)
_INITIAL_END_RE = re.compile(r"(?:^|[\s(«\"'])[А-ЯЁA-Z]\.$")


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
    if _STYLED_ARTICLE_RE.match(block.text.strip()):
        return "article"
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


def _strip_toc_suffix(text: str) -> str:
    """Убирает номер страницы и точки-заполнители в конце строки оглавления."""
    return _TOC_LEADER_RE.sub("", text.strip()).strip()


def _toc_entry_key(block: _Block) -> tuple[str, str] | None:
    """Ключ заголовка для сопоставления строки оглавления с заголовком в теле."""
    text = block.text.strip()
    if not text:
        return None
    if _PAGE_NUMBER_RE.match(text):
        return None
    cleaned = _strip_toc_suffix(text)
    kind = _heading_kind(block)
    if kind is None:
        kind = _canonical_heading_kind(cleaned)
    if kind is None:
        return None
    normalized = re.sub(r"[\s.:;,\-–—()«»\"']+", " ", cleaned).strip().casefold()
    return kind, normalized


def _is_toc_entry_like(block: _Block) -> bool:
    """Строка похожа на элемент оглавления, а не на текст нормы."""
    text = block.text.strip()
    if not text:
        return False
    if _is_structural_heading(block):
        return True
    if _PAGE_NUMBER_RE.match(text):
        return True
    cleaned = _strip_toc_suffix(text)
    if _SUBHEADING_RE.match(text) or _SUBHEADING_RE.match(cleaned):
        return True
    if re.search(r"[.…·]{2,}\s*\d{1,4}$", text) and len(text) <= 300:
        return True
    if _canonical_heading_kind(cleaned) is not None:
        return True
    return False


def _is_article_with_body(blocks: list[_Block], index: int) -> bool:
    if _heading_kind(blocks[index]) != "article":
        return False
    following = _next_non_empty(blocks, index)
    if following is None:
        return False
    # Нумерованный подзаголовок («1. Общие положения») в оглавлении — тоже
    # строка оглавления, а не начало текста нормы.
    return not _is_toc_entry_like(blocks[following])


def _find_body_start(blocks: list[_Block], toc_index: int) -> int:
    """Ищет начало основной части после оглавления.

    Надёжный признак: первый заголовок оглавления повторяется в теле документа
    (возможно, без точек-заполнителей и номеров страниц). Тогда тело начинается
    с этого повторного вхождения. Если повтор не найден, используется запасная
    эвристика: первая статья, за которой идёт содержательный абзац, а не
    очередная строка оглавления (заголовок/подзаголовок/номер страницы).
    """
    first_entry_index: int | None = None
    first_entry_key: tuple[str, str] | None = None
    for index in range(toc_index + 1, len(blocks)):
        key = _toc_entry_key(blocks[index])
        if key is not None:
            first_entry_index = index
            first_entry_key = key
            break
    if first_entry_index is not None and first_entry_key is not None:
        for index in range(first_entry_index + 1, len(blocks)):
            if _toc_entry_key(blocks[index]) == first_entry_key:
                return index

    article_index: int | None = None
    for index in range(toc_index + 1, len(blocks)):
        if _is_article_with_body(blocks, index):
            article_index = index
            break

    if article_index is None:
        # Оглавление есть, но статей с текстом не нашлось — пропускаем строки-заголовки.
        index = toc_index + 1
        while index < len(blocks) and _is_toc_entry_like(blocks[index]):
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
            # Точка в сокращении или инициалах («ст.», «ч.», «гл.», «№», «А. С.»)
            # не разрывает предложение.
            if _ABBREVIATION_END_RE.search(sentence) or _INITIAL_END_RE.search(sentence):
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
    paragraph_sign: str | None = None
    article: str | None = None
    paragraphs: list[_Block] = field(default_factory=list)


def _notes_scope(unit: _Unit) -> str | None:
    if unit.article is not None or not unit.paragraphs:
        return None
    first_text = unit.paragraphs[0].text.lstrip().lower()
    if not first_text.startswith("примечани"):
        return None
    if unit.paragraph_sign:
        return "Примечания к параграфу"
    if unit.chapter:
        return "Примечания к главе"
    if unit.section:
        return "Примечания к разделу"
    if unit.part:
        return "Примечания к части кодекса"
    return "Примечания"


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
    if unit.paragraph_sign:
        parts.append(f"Параграф: {unit.paragraph_sign}")
    if unit.article:
        parts.append(unit.article)
    else:
        scope = _notes_scope(unit)
        if scope:
            parts.append(scope)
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
                paragraph_context = current.paragraph_sign is not None
                is_subheading_only = all(
                    _SUBHEADING_RE.match(block.text)
                    and (block.bold or block.heading_style or paragraph_context)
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
            paragraph_sign=context.paragraph_sign,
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
            context.paragraph_sign = None
            context.article = None
            continue
        if kind == "subsection":
            flush()
            context.subsection = text
            context.chapter = None
            context.paragraph_sign = None
            context.article = None
            continue
        if kind == "paragraph_sign":
            # «§ N. ...» — подзаголовок внутри главы: храним отдельным полем
            # и не затираем им реальный ПОДРАЗДЕЛ. Следующий текст относится
            # к новому параграфу, а не к предыдущей статье.
            flush()
            context.paragraph_sign = text
            context.article = None
            continue
        if kind == "part":
            flush()
            context.part = text
            context.section = None
            context.subsection = None
            context.chapter = None
            context.paragraph_sign = None
            context.article = None
            continue
        if kind == "chapter":
            flush()
            context.chapter = text
            context.paragraph_sign = None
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
        current.paragraphs.append(block)

    flush()
    return units


def _looks_like_document_title(block: _Block) -> bool:
    """Название документа — явная короткая строка-заголовок, а не первый абзац текста."""
    if block.is_table or block.heading_style or _is_structural_heading(block):
        return False
    text = block.text.strip()
    if not text or _is_toc_marker(text):
        return False
    if len(text) > 160:
        return False
    if re.search(r"[.!?;]\s*$", text):
        return False
    if re.search(r"[.!?]\s+(?=[А-ЯЁA-Z])", text):
        return False
    if len(text.splitlines()) > 1:
        return False
    if _NORMATIVE_TEXT_RE.search(text):
        return False
    return text[0].isupper() or text[0] in "«\"№("


def _document_title(blocks: list[_Block], fallback: str | None) -> tuple[str, int]:
    # Название берём только по явным признакам (короткая строка без знаков конца
    # предложения, оформление/стиль), иначе используем запасное имя из файла.
    if blocks and not blocks[0].is_table and _looks_like_document_title(blocks[0]):
        if len(blocks) >= 2 or blocks[0].heading_style:
            return blocks[0].text, 1
    if fallback:
        return fallback, 0
    return "Документ", 0


def _has_service_preamble(blocks: list[_Block], start: int, end: int) -> bool:
    for block in blocks[start:end]:
        lowered = block.text.casefold()
        if any(marker in lowered for marker in _SERVICE_PREAMBLE_MARKERS):
            return True
    return False


def _first_structural_heading(blocks: list[_Block], start: int) -> int | None:
    for index in range(start, len(blocks)):
        if _heading_kind(blocks[index]) is not None:
            return index
    return None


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
        body_start = _find_body_start(blocks, toc_index)
    else:
        first_heading = _first_structural_heading(blocks, content_start)
        if (
            first_heading is not None
            and first_heading > content_start
            and _has_service_preamble(blocks, content_start, first_heading)
        ):
            # Официальная преамбула и история изменений (до первого раздела/главы/статьи)
            # не являются нормами права и в индекс не попадают.
            body_start = first_heading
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
