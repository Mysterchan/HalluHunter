from __future__ import annotations


from dataclasses import dataclass
import asyncio
import logging
import time
from typing import Any

from openai import OpenAI, AsyncOpenAI, APIConnectionError, APITimeoutError, APIStatusError

from .config import resolve_api_key, resolve_base_url


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMResponse:
    content: str
    total_tokens: int
    raw: Any


class LLM:
    def __init__(
        self,
        model: str,
        provider: str = "openai",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 1.0,
        max_tokens: int = 1024,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        extra_body: dict[str, Any] | None = None,
        stream: bool = False,
        stream_options: dict[str, Any] | None = None,
        retries: int = 6,
        retry_backoff: float = 1.5,
        force_system_to_user: bool = False,
        timeout: float = 60.0,
    ) -> None:
        if retries < 1 or timeout <= 0 or retry_backoff < 0:
            raise ValueError("retries and timeout must be positive; backoff must be nonnegative")
        self.model = model
        self.provider = provider
        self.api_key = resolve_api_key(provider, api_key or None)
        self.base_url = base_url or resolve_base_url(provider, "")

        if not self.api_key or api_key == "":
            raise ValueError(
                f"API key for provider '{provider}' is required but not found.\
                             please check the halluhunter.llm.config for more details."
            )

        if not self.base_url:
            raise ValueError(
                f"Base URL for provider '{provider}' is required but not found.\
                             please check the halluhunter.llm.config for more details."
            )

        self.temperature = temperature
        self.max_tokens = max_tokens
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.extra_body = extra_body
        self.stream = stream
        self.stream_options = stream_options
        self.retries = retries
        self.retry_backoff = retry_backoff
        self.force_system_to_user = force_system_to_user

        self.client = OpenAI(
            api_key=self.api_key, base_url=self.base_url or None, max_retries=0, timeout=timeout
        )
        self._async_client = None
        self._client_options = dict(
            api_key=self.api_key, base_url=self.base_url, max_retries=0, timeout=timeout
        )

    @property
    def async_client(self):
        if self._async_client is None:
            self._async_client = AsyncOpenAI(**self._client_options)
        return self._async_client

    async def finish_async_requests(self):
        if self._async_client is not None:
            client, self._async_client = self._async_client, None
            await client.close()

    def _filter_messages(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        filtered = [
            message
            for message in messages
            if not ("valid" in message and message["valid"] is False)
        ]
        if self.force_system_to_user and filtered:
            if filtered[0].get("role") == "system":
                filtered[0] = {"role": "user", "content": filtered[0].get("content", "")}
        return filtered

    def _build_request(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._filter_messages(messages),
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
        }
        if self.extra_body is not None:
            payload["extra_body"] = self.extra_body
        if self.stream is not None:
            payload["stream"] = self.stream
        if self.stream_options is not None:
            payload["stream_options"] = self.stream_options
        return payload

    @staticmethod
    def _retryable(exc):
        return isinstance(exc, (APIConnectionError, APITimeoutError)) or (
            isinstance(exc, APIStatusError)
            and (exc.status_code in {408, 409, 429} or exc.status_code >= 500)
        )

    def close(self):
        self.client.close()

    async def aclose(self):
        self.client.close()
        await self.finish_async_requests()

    def _parse_response(self, response: Any) -> LLMResponse:
        raw = response.model_dump()
        content = raw.get("choices", [{}])[0].get("message", {}).get("content", "")
        usage = raw.get("usage", {})
        total_tokens = usage.get("total_tokens", 0)
        return LLMResponse(content=content or "", total_tokens=total_tokens, raw=raw)

    def _parse_stream(self, response: Any) -> LLMResponse:
        content = ""
        total_tokens = 0
        for chunk in response:
            if hasattr(chunk, "usage") and hasattr(chunk.usage, "total_tokens"):
                total_tokens += chunk.usage.total_tokens
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if hasattr(delta, "content") and delta.content:
                content += delta.content
        return LLMResponse(content=content.strip(), total_tokens=total_tokens, raw=None)

    async def _parse_stream_async(self, response: Any) -> LLMResponse:
        content = ""
        total_tokens = 0
        async for chunk in response:
            if hasattr(chunk, "usage") and hasattr(chunk.usage, "total_tokens"):
                total_tokens += chunk.usage.total_tokens
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if hasattr(delta, "content") and delta.content:
                content += delta.content
        return LLMResponse(content=content.strip(), total_tokens=total_tokens, raw=None)

    def complete(self, messages: list[dict[str, str]]) -> LLMResponse:
        payload = self._build_request(messages)
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                response = self.client.chat.completions.create(**payload)
                if self.stream:
                    return self._parse_stream(response)
                return self._parse_response(response)
            except Exception as exc:
                last_error = exc
                if not self._retryable(exc):
                    raise
                logger.warning(
                    "LLM call failed (attempt %s/%s): %s",
                    attempt + 1,
                    self.retries,
                    type(exc).__name__,
                )
                if attempt + 1 < self.retries:
                    time.sleep(self.retry_backoff * (attempt + 1))

        raise RuntimeError("LLM request failed after retries") from last_error

    async def acomplete(self, messages: list[dict[str, str]]) -> LLMResponse:
        payload = self._build_request(messages)
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                response = await self.async_client.chat.completions.create(**payload)
                if self.stream:
                    return await self._parse_stream_async(response)
                return self._parse_response(response)
            except Exception as exc:
                last_error = exc
                if not self._retryable(exc):
                    raise
                logger.warning(
                    "Async LLM call failed (attempt %s/%s): %s",
                    attempt + 1,
                    self.retries,
                    type(exc).__name__,
                )
                if attempt + 1 < self.retries:
                    await asyncio.sleep(self.retry_backoff * (attempt + 1))

        raise RuntimeError("Async LLM request failed after retries") from last_error


def clean_llm_content(content: str) -> str:
    cleaned = content.strip()
    while "\n" in cleaned:
        cleaned = cleaned.replace("\n", "")
    while "**" in cleaned:
        cleaned = cleaned.replace("**", "")
    return cleaned
