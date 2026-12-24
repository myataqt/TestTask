from __future__ import annotations

from app.local_models import LocalLlamaLLM


class _FakeResponse:
    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return {"choices": [{"message": {"content": "  Ответ модели.  "}}]}


class _FakeClient:
    def __init__(self) -> None:
        self.url = None
        self.payload = None

    def post(self, url, json):
        self.url = url
        self.payload = json
        return _FakeResponse()


def test_local_llm_generate_uses_deterministic_decoding_payload():
    llm = object.__new__(LocalLlamaLLM)
    client = _FakeClient()
    llm._client = client
    llm._base_url = "http://127.0.0.1:12345"

    answer = llm.generate([{"role": "user", "content": "Вопрос"}])

    assert answer == "Ответ модели."
    assert client.url == "http://127.0.0.1:12345/v1/chat/completions"
    assert client.payload["temperature"] == 0.0
    assert client.payload["top_p"] == 1.0
    assert client.payload["seed"] == 42
    assert client.payload["messages"] == [{"role": "user", "content": "Вопрос"}]
