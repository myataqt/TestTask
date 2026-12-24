from __future__ import annotations

import math

import pytest

from app.retrieval import Retriever
from app.storage import StoredChunk


class FakeStorage:
    def __init__(self, chunks: list[StoredChunk]):
        self.chunks = chunks

    def get_all_chunks(self) -> list[StoredChunk]:
        return list(self.chunks)

    def count_chunks(self) -> int:
        return len(self.chunks)


class FixedEmbedder:
    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class RecordingReranker:
    def __init__(self, scores: dict[str, float], default: float = 0.01):
        self.scores = scores
        self.default = default
        self.calls: list[list[str]] = []

    def score(self, query: str, passages) -> list[float]:
        passages = list(passages)
        self.calls.append(passages)
        return [self.scores.get(passage, self.default) for passage in passages]


def make_chunks(count: int) -> list[StoredChunk]:
    chunks = []
    for index in range(count):
        angle = math.radians(1.0 * (count - index))
        chunks.append(
            StoredChunk(
                id=index + 1,
                document_id=1,
                filename="test.docx",
                ordinal=index,
                text=f"фрагмент-{index}",
                embedding=[math.cos(angle), math.sin(angle)],
            )
        )
    return chunks


def test_default_candidate_pool_is_large_enough_and_target_at_rank_20_is_returned():
    chunks = make_chunks(40)
    target = chunks[19]  # 20-й по косинусной близости при candidate_k=8 был бы отброшен
    storage = FakeStorage(chunks)
    reranker = RecordingReranker({target.text: 0.95})
    retriever = Retriever(storage, FixedEmbedder(), reranker)

    assert retriever.candidate_k >= 32
    assert retriever.source_n == 6
    assert retriever.source_n <= retriever.candidate_k

    result = retriever.retrieve("вопрос про целевую статью")

    assert [chunk.id for chunk in result] == [target.id]
    assert reranker.calls, "Reranker не вызывался"
    scored_passages = reranker.calls[0]
    assert len(scored_passages) == retriever.candidate_k
    assert target.text in scored_passages


def test_old_small_candidate_pool_would_miss_the_same_target():
    chunks = make_chunks(40)
    target = chunks[19]
    storage = FakeStorage(chunks)
    reranker = RecordingReranker({target.text: 0.95})
    retriever = Retriever(storage, FixedEmbedder(), reranker, candidate_k=8, source_n=4)

    result = retriever.retrieve("вопрос про целевую статью")

    assert target.text not in reranker.calls[0]
    assert target.id not in [chunk.id for chunk in result]


def test_fragments_below_threshold_are_not_returned():
    chunks = make_chunks(40)
    storage = FakeStorage(chunks)
    reranker = RecordingReranker({}, default=0.0)
    retriever = Retriever(storage, FixedEmbedder(), reranker, min_score=0.05)

    assert retriever.retrieve("вопрос не по теме") == []
    assert len(reranker.calls[0]) == retriever.candidate_k


def test_result_is_limited_by_source_n_and_sorted_by_reranker_score():
    chunks = make_chunks(10)
    scores = {chunk.text: 0.1 * (index + 1) for index, chunk in enumerate(chunks)}
    storage = FakeStorage(chunks)
    reranker = RecordingReranker(scores)
    retriever = Retriever(storage, FixedEmbedder(), reranker, candidate_k=10, source_n=3, min_score=0.05)

    result = retriever.retrieve("вопрос")

    assert len(result) == 3
    assert [chunk.id for chunk in result] == [10, 9, 8]


def test_fragment_at_exact_min_score_is_returned():
    chunks = make_chunks(10)
    target = chunks[0]
    storage = FakeStorage(chunks)
    reranker = RecordingReranker({target.text: 0.25}, default=0.24)
    retriever = Retriever(
        storage,
        FixedEmbedder(),
        reranker,
        candidate_k=10,
        source_n=3,
        min_score=0.25,
    )

    result = retriever.retrieve("вопрос")

    assert [chunk.id for chunk in result] == [target.id]


def test_invalid_retriever_settings_are_rejected():
    storage = FakeStorage([])
    with pytest.raises(ValueError):
        Retriever(storage, FixedEmbedder(), RecordingReranker({}), candidate_k=0)
    with pytest.raises(ValueError):
        Retriever(storage, FixedEmbedder(), RecordingReranker({}), candidate_k=8, source_n=9)
    with pytest.raises(ValueError):
        Retriever(storage, FixedEmbedder(), RecordingReranker({}), min_score=1.5)
