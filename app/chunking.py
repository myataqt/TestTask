from __future__ import annotations

import io

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph


class DocumentExtractionError(ValueError):
    """Ошибка чтения .docx, текст которой можно показать пользователю."""


def _normalize_block(text: str) -> str:
    # Убираем лишние пробелы и переносы строк, чтобы текст занимал предсказуемое место.
    return " ".join(text.split())


def extract_docx_text(data: bytes) -> str:
    """Достаёт текст из абзацев и таблиц .docx в порядке документа."""
    if not data:
        raise DocumentExtractionError("Файл пустой.")
    try:
        document = Document(io.BytesIO(data))
        blocks: list[str] = []
        # Идём по элементам тела документа по порядку: так абзацы и таблицы не перемешиваются.
        for child in document.element.body.iterchildren():
            if child.tag == qn("w:p"):
                text = _normalize_block(Paragraph(child, document).text)
                if text:
                    blocks.append(text)
            elif child.tag == qn("w:tbl"):
                table = Table(child, document)
                for row in table.rows:
                    for cell in row.cells:
                        text = _normalize_block(cell.text)
                        if text:
                            blocks.append(text)
    except Exception as exc:
        # Повреждённый или не .docx файл python-docx обычно роняет разными исключениями —
        # ловим их все и отдаём одно понятное сообщение.
        raise DocumentExtractionError(
            "Не удалось прочитать документ .docx. Убедитесь, что файл не повреждён."
        ) from exc

    if not blocks:
        raise DocumentExtractionError("Не удалось извлечь текст из документа .docx.")
    return "\n".join(blocks)


def _is_word_start(text: str, index: int) -> bool:
    return text[index] != " " and (index == 0 or text[index - 1] == " ")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Режет текст на фрагменты длиной до chunk_size символов с перекрытием около overlap.

    Границы стараемся ставить на пробелах, чтобы не разрывать слова, а перекрытие
    помогает не потерять смысл предложения на стыке двух фрагментов.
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

    # Допустимые границы перекрытия: не строго overlap, а ±20 символов,
    # чтобы иметь возможность выбрать ближайшее начало слова.
    overlap_low = max(1, overlap - 20)
    overlap_high = min(chunk_size - 1, overlap + 20)

    chunks: list[str] = []
    start = 0
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Конец фрагмента — последний пробел в пределах лимита.
            space = normalized.rfind(" ", start + 1, end + 1)
            if space > start:
                end = space

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break

        # Ищем начало следующего фрагмента примерно за overlap символов до конца текущего,
        # по возможности на границе слова.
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
        # Страховка от зацикливания: следующий фрагмент обязан начинаться дальше текущего.
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks
