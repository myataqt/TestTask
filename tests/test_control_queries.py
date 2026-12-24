from __future__ import annotations

import math
import re

import pytest

from app.chunking import chunk_docx
from app.retrieval import Retriever
from app.storage import StoredChunk
from tests.conftest import DEMO_FILENAMES, KOBS, TK, UK, demo_bytes, split_chunk

# Лексический детерминированный embedder/reranker — заглушка для проверки механики
# чанкинга, контекстных заголовков и plumbing поиска без тяжёлых моделей.
# Это НЕ измерение качества реальных e5/reranker: качество подтверждается только
# бенчмарком на реальных моделях. TF-IDF по характерным основам + доля совпавших основ вопроса.
VOCAB = (
    "патронат",
    "воспитан",
    "растор",
    "договор",
    "регулир",
    "перевест",
    "перевод",
    "местност",
    "соглас",
    "ребен",
    "ребён",
    "историко",
    "культурн",
    "наследи",
    "народ",
    "бережн",
    "природ",
    "изготовл",
    "поддельн",
    "денег",
    "денеж",
    "бумаг",
    "организованн",
    "групп",
    "пяти",
    "пятнадцати",
    "штраф",
)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[а-яёa-z0-9]+", text.casefold())


def _matches(token: str, stem: str) -> bool:
    return token.startswith(stem)


def _raw_counts(text: str) -> list[int]:
    tokens = _tokens(text)
    return [
        int(any(_matches(token, stem) for token in tokens)) for stem in VOCAB
    ]


class LexicalEmbedder:
    def __init__(self, idf: list[float]):
        self.idf = idf

    def _vector(self, text: str) -> list[float]:
        values = [count * weight for count, weight in zip(_raw_counts(text), self.idf)]
        norm = sum(value * value for value in values) ** 0.5
        if norm == 0:
            return values
        return [value / norm for value in values]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)


class LexicalReranker:
    """Оценивает, какую долю значимых основ вопроса содержит фрагмент."""

    def score(self, query, passages):
        query_terms = [
            stem for stem, count in zip(VOCAB, _raw_counts(query)) if count
        ]
        if not query_terms:
            return [0.0 for _ in passages]
        scores = []
        for passage in passages:
            counts = _raw_counts(passage)
            matched = sum(
                1
                for stem in query_terms
                if counts[VOCAB.index(stem)]
            )
            scores.append(matched / len(query_terms))
        return scores


class _ChunkStorage:
    def __init__(self, chunks: list[StoredChunk]):
        self._chunks = chunks

    def get_all_chunks(self):
        return list(self._chunks)

    def count_chunks(self):
        return len(self._chunks)


@pytest.fixture(scope="module")
def lexical_retriever() -> Retriever:
    rows: list[tuple[str, int, int, str]] = []
    for document_id, filename in enumerate(DEMO_FILENAMES, start=1):
        raw_chunks = chunk_docx(demo_bytes(filename), filename=filename)
        for ordinal, text in enumerate(raw_chunks):
            rows.append((filename, document_id, ordinal, text))
    counts = [_raw_counts(text) for _, _, _, text in rows]
    total = len(rows)
    idf = []
    for index in range(len(VOCAB)):
        df = sum(1 for row in counts if row[index])
        idf.append(math.log((total + 1) / (df + 1)) + 1.0)
    embedder = LexicalEmbedder(idf)
    chunks = [
        StoredChunk(
            id=chunk_id,
            document_id=document_id,
            filename=filename,
            ordinal=ordinal,
            text=text,
            embedding=embedder.embed_documents([text])[0],
        )
        for chunk_id, (filename, document_id, ordinal, text) in enumerate(rows, start=1)
    ]
    storage = _ChunkStorage(chunks)
    return Retriever(storage, embedder, LexicalReranker())


CONTROL_QUERIES = [
    (
        "Расторжение договора патронатного воспитания в какой статье регулируется",
        KOBS,
        ("Статья 175.",),
        ("расторгнут досрочно", "патронатн"),
    ),
    (
        "Могут ли меня перевести на другую работу в другой местности без моего согласия?",
        TK,
        ("Статья 33.", "Статья 321."),
        ("согласия",),
    ),
    (
        "какая статья регулирует отношение ребенка к историко-культурному наследию "
        "Республики Беларусь и других народов, бережное отношение к природе",
        KOBS,
        ("Статья 190.",),
        ("историко-культурное наследие",),
    ),
    (
        "что предусмотрено за изготовление поддельных денег",
        UK,
        ("Статья 221.",),
        ("изготовление", "поддельных", "штраф"),
    ),
    (
        "что предусмотрено за изготовление поддельных денег организованной группой",
        UK,
        ("Статья 221.",),
        ("организованной группой", "от пяти до пятнадцати лет со штрафом"),
    ),
]


@pytest.mark.parametrize(("question", "expected_filename", "expected_headers", "facts"), CONTROL_QUERIES)
def test_retrieval_top_k_finds_expected_article_for_control_question(
    lexical_retriever, question, expected_filename, expected_headers, facts
):
    results = lexical_retriever.retrieve(question)

    assert results, f"Поиск ничего не вернул для: {question}"
    matching = []
    for chunk in results:
        header, body = split_chunk(chunk.text)
        if chunk.filename == expected_filename and any(
            marker in header for marker in expected_headers
        ):
            matching.append((header, body, chunk))
    assert matching, [(c.filename, split_chunk(c.text)[0]) for c in results]
    header, body, top = matching[0]
    for fact in facts:
        assert fact.casefold() in top.text.casefold(), (question, fact, top.text[:300])


def test_retrieval_top_k_returns_expected_article_for_counterfeit_money_queries(
    lexical_retriever,
):
    for question in (
        "что предусмотрено за изготовление поддельных денег",
        "что предусмотрено за изготовление поддельных денег организованной группой",
    ):
        results = lexical_retriever.retrieve(question)
        assert results
        top_header, _ = split_chunk(results[0].text)
        assert "Статья 221." in top_header
        for chunk in results:
            header, body = split_chunk(chunk.text)
            if "Статья 221." in header:
                assert "Статья 222." not in body
                assert "Статья 223." not in body
