import asyncio
from types import SimpleNamespace

import httpx
import pytest
from openai import AuthenticationError, RateLimitError
from halluhunter.llm.llm import LLM
from halluhunter.llm.config import resolve_base_url, get_settings


def model():
    return LLM(
        "fake-model",
        api_key="offline-test-key",
        base_url="https://example.invalid/v1",
        retries=3,
        retry_backoff=0,
    )


def response():
    return SimpleNamespace(
        model_dump=lambda: {
            "choices": [{"message": {"content": "Yes"}}],
            "usage": {"total_tokens": 7},
        }
    )


def test_request_preserves_temperature_and_filters_without_mutation():
    llm = model()
    try:
        messages = [
            {"role": "system", "content": "Rules"},
            {"role": "user", "content": "ignored", "valid": False},
        ]
        llm.force_system_to_user = True
        llm.temperature = 0.2
        payload = llm._build_request(messages)
        assert payload["temperature"] == 0.2
        assert payload["messages"] == [{"role": "user", "content": "Rules"}]
        assert messages[0]["role"] == "system"
        assert llm.client.max_retries == 0
    finally:
        llm.close()


def test_authentication_error_is_not_retried(monkeypatch):
    llm = model()
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        raise AuthenticationError(
            "invalid",
            response=httpx.Response(401, request=httpx.Request("POST", "https://example.invalid")),
            body=None,
        )

    monkeypatch.setattr(llm.client.chat.completions, "create", create)
    try:
        with pytest.raises(AuthenticationError):
            llm.complete([])
        assert len(calls) == 1
    finally:
        llm.close()


def test_transient_failure_is_retried(monkeypatch):
    llm = model()
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if len(calls) < 3:
            raise RateLimitError(
                "limited",
                response=httpx.Response(
                    429, request=httpx.Request("POST", "https://example.invalid")
                ),
                body=None,
            )
        return response()

    monkeypatch.setattr(llm.client.chat.completions, "create", create)
    try:
        assert llm.complete([]).total_tokens == 7
        assert len(calls) == 3
    finally:
        llm.close()


def test_async_client_can_be_used_across_pipeline_event_loops(monkeypatch):
    llm = model()
    clients = []

    class AsyncClient:
        def __init__(self, **kwargs):
            self.closed = False
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
            clients.append(self)

        async def create(self, **kwargs):
            return response()

        async def close(self):
            self.closed = True

    monkeypatch.setattr("halluhunter.llm.llm.AsyncOpenAI", AsyncClient)

    async def batch():
        try:
            return await llm.acomplete([])
        finally:
            await llm.finish_async_requests()

    try:
        assert asyncio.run(batch()).content == "Yes"
        assert asyncio.run(batch()).content == "Yes"
        assert len(clients) == 2
        assert all(client.closed for client in clients)
    finally:
        llm.close()


def test_official_endpoint_defaults(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    monkeypatch.setattr("halluhunter.llm.config._select_root_paths", lambda: [tmp_path])
    get_settings.cache_clear()
    try:
        assert resolve_base_url("openai", "") == "https://api.openai.com/v1"
        assert (
            resolve_base_url("gemini", "")
            == "https://generativelanguage.googleapis.com/v1beta/openai/"
        )
    finally:
        get_settings.cache_clear()
