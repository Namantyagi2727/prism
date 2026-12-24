import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx

from prism.providers.base import (
    BaseProvider,
    ChatResult,
    Chunk,
    Message,
    ProviderError,
    UnsupportedFeature,
    Usage,
    error_for_status,
    sort_params,
)


def usage_from_openai(usage: Any) -> Usage | None:
    if not isinstance(usage, dict) or usage.get("prompt_tokens") is None:
        return None
    details = usage.get("prompt_tokens_details") or {}
    return Usage(
        prompt_tokens=int(usage["prompt_tokens"]),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        cache_read_tokens=int(details.get("cached_tokens") or 0),
        cache_write_tokens=int(details.get("cache_write_tokens") or 0),
    )


def _error_text(body: bytes) -> str:
    try:
        error = json.loads(body)["error"]
        return str(error["message"] if isinstance(error, dict) else error)
    except (ValueError, KeyError, TypeError):
        return ""


class OpenAICompatibleProvider(BaseProvider):
    """Any service that speaks the OpenAI chat format, at any address."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str = "",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # The router sets the time limit for each route, so there's none here.
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(None, connect=5.0),
            limits=httpx.Limits(max_connections=1000, max_keepalive_connections=100),
        )

    @property
    def configured(self) -> bool:
        return bool(self._headers)

    def _body(
        self, messages: list[Message], model: str, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        return {"model": model, "messages": messages, **params}

    async def chat(
        self, messages: list[Message], model: str, /, **params: Any
    ) -> ChatResult:
        body = self._body(messages, model, params)
        try:
            response = await self._client.post(
                self._url, json=body, headers=self._headers
            )
        except httpx.HTTPError as exc:
            raise ProviderError("couldn't be reached", down=True) from exc
        if response.status_code >= 400:
            raise error_for_status(response.status_code, _error_text(response.content))
        try:
            raw = response.json()
            raw["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError("sent a reply Prism can't read", down=True) from exc
        return ChatResult(raw=raw, usage=usage_from_openai(raw.get("usage")))

    async def stream(
        self, messages: list[Message], model: str, /, **params: Any
    ) -> AsyncIterator[Chunk]:
        body = {
            **self._body(messages, model, params),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        try:
            async with self._client.stream(
                "POST", self._url, json=body, headers=self._headers
            ) as response:
                if response.status_code >= 400:
                    raise error_for_status(
                        response.status_code, _error_text(await response.aread())
                    )
                async for data in _sse_data(response):
                    if data == b"[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                    except ValueError as exc:
                        raise ProviderError(
                            "sent a reply Prism can't read", down=True
                        ) from exc
                    if "error" in chunk:
                        raise ProviderError("failed partway through", down=True)
                    yield chunk
        except httpx.HTTPError as exc:
            raise ProviderError("couldn't be reached", down=True) from exc

    async def close(self) -> None:
        await self._client.aclose()


async def _sse_data(response: httpx.Response) -> AsyncIterator[bytes]:
    # Not aiter_lines(): that also splits on characters such as U+2028, which
    # are allowed inside a JSON string.
    buffer = b""
    async for piece in response.aiter_bytes():
        buffer += piece
        *lines, buffer = buffer.split(b"\n")
        for line in lines:
            if line.startswith(b"data:"):
                yield line[5:].strip()
    if buffer.startswith(b"data:"):
        yield buffer[5:].strip()


# https://docs.ollama.com/api/openai-compatibility, checked 2026-12-22.
# Ollama ignores every other field without saying so.
_OLLAMA_FIELDS = frozenset(
    {
        "frequency_penalty",
        "max_completion_tokens",
        "max_tokens",
        "presence_penalty",
        "reasoning_effort",
        "response_format",
        "seed",
        "stop",
        "temperature",
        "tools",
        "top_p",
    }
)


class OllamaProvider(OpenAICompatibleProvider):
    @property
    def configured(self) -> bool:
        return True

    def check(
        self, messages: list[Message], model: str, params: Mapping[str, Any]
    ) -> tuple[str, ...]:
        for message in messages:
            if message.get("name") and message.get("role") != "tool":
                raise UnsupportedFeature(self.name, "messages.name")
            content = message.get("content")
            for part in content if isinstance(content, list) else []:
                kind = part.get("type")
                if kind == "image_url":
                    if not str(part["image_url"].get("url")).startswith("data:"):
                        raise UnsupportedFeature(
                            self.name, "image_url", "send the image as base64 instead"
                        )
                elif kind != "text":
                    raise UnsupportedFeature(self.name, f"content type {kind}")
        return sort_params(self.name, params, _OLLAMA_FIELDS)[1]

    def _body(
        self, messages: list[Message], model: str, params: Mapping[str, Any]
    ) -> dict[str, Any]:
        send, _ = sort_params(self.name, params, _OLLAMA_FIELDS)
        # Ollama also ignores the developer role, the newer name for system.
        renamed = [
            {**m, "role": "system"} if m.get("role") == "developer" else m
            for m in messages
        ]
        return super()._body(renamed, model, send)
