from collections.abc import AsyncIterator, Mapping
from typing import Any

import anthropic
import httpx2

from prism.providers.anthropic_format import (
    NAME,
    StreamTranslator,
    to_reply,
    to_request,
)
from prism.providers.base import (
    BaseProvider,
    ChatResult,
    Chunk,
    Message,
    ProviderError,
    error_for_status,
)

_STATUS_FOR_TYPE = {"overloaded_error": 529, "rate_limit_error": 429}
# How a spend limit set in the Claude Console starts. It's a 400 with no code of
# its own, so the wording is all there is to go by.
# https://platform.claude.com/docs/en/api/rate-limits#setting-your-own-spend-limit
_SPEND_LIMIT = "You have reached your specified"


def _translate_error(exc: anthropic.APIError | httpx2.TransportError) -> ProviderError:
    # The SDK doesn't wrap a connection that drops partway through a stream.
    # https://platform.claude.com/docs/en/api/errors#sdk-error-types
    if isinstance(exc, httpx2.TransportError):
        return ProviderError("lost the connection partway through", down=True)
    if isinstance(exc, anthropic.APITimeoutError):
        return error_for_status(504)
    if isinstance(exc, anthropic.APIStatusError):
        error = exc.body.get("error") if isinstance(exc.body, dict) else None
        error = error if isinstance(error, dict) else {}
        details = str(error.get("message") or "")
        if details.startswith(_SPEND_LIMIT):
            return error_for_status(402)
        # An error inside a stream arrives after a 200, so go by its type.
        status = _STATUS_FOR_TYPE.get(str(error.get("type")), exc.status_code)
        if status < 400:
            return ProviderError("failed partway through", down=True)
        return error_for_status(status, details)
    return ProviderError("couldn't be reached", down=True)


# Makes Claude say how much it has thought so far. Otherwise that's only known at
# the very end, and an app that leaves early would hide what it cost.
# https://platform.claude.com/docs/en/build-with-claude/thinking/reference/blocks
_COUNT_THINKING = {"anthropic-beta": "thinking-token-count-2026-05-13"}


class AnthropicProvider(BaseProvider):
    name = NAME

    def __init__(self, api_key: str, base_url: str) -> None:
        self._configured = bool(api_key)
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key or "not-set",
            base_url=base_url,
            # The router limits the time and moves on to the next provider.
            max_retries=0,
            timeout=anthropic.Timeout(None, connect=5.0),
        )
        self._create: Any = self._client.messages.create

    @property
    def configured(self) -> bool:
        return self._configured

    def check(
        self, messages: list[Message], model: str, params: Mapping[str, Any]
    ) -> tuple[str, ...]:
        return to_request(messages, model, params)[1]

    async def chat(
        self, messages: list[Message], model: str, /, **params: Any
    ) -> ChatResult:
        body, _ = to_request(messages, model, params)
        try:
            message = await self._create(**body, timeout=None)
        except (anthropic.APIError, httpx2.TransportError) as exc:
            raise _translate_error(exc) from exc
        try:
            raw, usage = to_reply(message.model_dump(warnings=False))
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ProviderError("sent a reply Prism can't read", down=True) from exc
        return ChatResult(raw=raw, usage=usage)

    async def stream(
        self, messages: list[Message], model: str, /, **params: Any
    ) -> AsyncIterator[Chunk]:
        body, _ = to_request(messages, model, params)
        translator = StreamTranslator()
        try:
            async with await self._create(
                **body, stream=True, timeout=None, extra_headers=_COUNT_THINKING
            ) as events:
                async for event in events:
                    for chunk in translator.feed(event.model_dump(warnings=False)):
                        yield chunk
        except (anthropic.APIError, httpx2.TransportError) as exc:
            raise _translate_error(exc) from exc

    async def close(self) -> None:
        await self._client.close()
