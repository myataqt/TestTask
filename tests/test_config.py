from __future__ import annotations

import pytest

from app.config import Settings


def clear_retrieval_env(monkeypatch):
    for name in (
        "RAG_CANDIDATE_K",
        "RAG_SOURCE_N",
        "RAG_RERANKER_MIN_SCORE",
    ):
        monkeypatch.delenv(name, raising=False)


def test_default_retrieval_settings_match_spec(monkeypatch):
    clear_retrieval_env(monkeypatch)
    settings = Settings.from_env()

    assert settings.candidate_k >= 32
    assert settings.source_n == 6
    assert settings.source_n <= settings.candidate_k


def test_retrieval_settings_are_loaded_from_environment(monkeypatch):
    clear_retrieval_env(monkeypatch)
    monkeypatch.setenv("RAG_CANDIDATE_K", "50")
    monkeypatch.setenv("RAG_SOURCE_N", "7")
    monkeypatch.setenv("RAG_RERANKER_MIN_SCORE", "0.12")

    settings = Settings.from_env()

    assert settings.candidate_k == 50
    assert settings.source_n == 7
    assert settings.reranker_min_score == 0.12


@pytest.mark.parametrize("value", ["abc", "-0.1", "1.5", "nan"])
def test_invalid_reranker_threshold_is_rejected(monkeypatch, value):
    clear_retrieval_env(monkeypatch)
    monkeypatch.setenv("RAG_RERANKER_MIN_SCORE", value)

    with pytest.raises(ValueError) as exc_info:
        Settings.from_env()

    assert "RAG_RERANKER_MIN_SCORE" in str(exc_info.value)


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("RAG_CANDIDATE_K", "abc"),
        ("RAG_CANDIDATE_K", "0"),
        ("RAG_CANDIDATE_K", "-5"),
        ("RAG_SOURCE_N", "abc"),
        ("RAG_SOURCE_N", "0"),
        ("RAG_SOURCE_N", "-1"),
    ],
)
def test_invalid_retrieval_setting_raises_clear_error(monkeypatch, variable, value):
    clear_retrieval_env(monkeypatch)
    monkeypatch.setenv(variable, value)

    with pytest.raises(ValueError) as exc_info:
        Settings.from_env()

    assert variable in str(exc_info.value)


def test_source_n_cannot_exceed_candidate_k_from_environment(monkeypatch):
    clear_retrieval_env(monkeypatch)
    monkeypatch.setenv("RAG_CANDIDATE_K", "8")
    monkeypatch.setenv("RAG_SOURCE_N", "9")

    with pytest.raises(ValueError) as exc_info:
        Settings.from_env()

    message = str(exc_info.value)
    assert "RAG_SOURCE_N" in message or "RAG_CANDIDATE_K" in message
