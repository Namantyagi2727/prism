"""A provider for tests that answers, fails or breaks on demand."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from prism.providers.base import (
    BaseProvider,
    ChatResult,
    Chunk,
    Message,
    ProviderError,
    Usage,
)

USAGE = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}


class FakeProvider(BaseProvider):
    def __init__(
        self,
        error: Exception | None = None,
        *,
        text: str = "hello there",
        breaks_after: int | None = None,
        delay_s: float = 0,
        finish: str = "stop",
    ) -> None:
        self.name = "fake"
        self.error = error
        self.text = text
        self.breaks_after = breaks_after
        self.delay_s = delay_s
        self.finish = finish
        self.seen: list[tuple[list[Message], str, dict[str, Any]]] = []
        self.closed = False

    async def chat(
        self, messages: list[Message], model: str, /, **params: Any
    ) -> ChatResult:
        self.seen.append((messages, model, params))
        await asyncio.sleep(self.delay_s)
        if self.error:
            raise self.error
        message = {"role": "assistant", "content": self.text}
        raw = {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": 1,
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": self.finish}],
            "usage": dict(USAGE),
        }
        return ChatResult(raw=raw, usage=Usage(1000, 100))

    async def stream(
        self, messages: list[Message], model: str, /, **params: Any
    ) -> AsyncIterator[Chunk]:
        self.seen.append((messages, model, params))
        if self.error:
            raise self.error
        base = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": 1}
        try:
            for i, word in enumerate(self.text.split(" ")):
                if i == self.breaks_after:
                    raise ProviderError("failed partway through", down=True)
                delta = {"content": word if i == 0 else f" {word}"}
                if i == 0:
                    delta["role"] = "assistant"
                choice = {"index": 0, "delta": delta, "finish_reason": None}
                yield {**base, "model": model, "choices": [choice]}
                await asyncio.sleep(self.delay_s)
            done = {"index": 0, "delta": {}, "finish_reason": self.finish}
            yield {**base, "model": model, "choices": [done]}
            yield {**base, "model": model, "choices": [], "usage": dict(USAGE)}
        finally:
            self.closed = True


DOWN = ProviderError("couldn't be reached", down=True)
