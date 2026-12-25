from collections.abc import AsyncIterator
from typing import Any

from prism.providers.base import BaseProvider, ChatResult, Chunk, Message, Usage

_USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


class MockProvider(BaseProvider):
    """Canned replies for tests and load tests. Never a fallback for real traffic."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._id = f"chatcmpl-{name}"
        self._text = f"[{name.replace('-', ' ')} response]"

    async def chat(
        self, messages: list[Message], model: str, /, **params: Any
    ) -> ChatResult:
        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": self._text},
            "finish_reason": "stop",
        }
        raw = {
            "id": self._id,
            "object": "chat.completion",
            "model": model,
            "choices": [choice],
            "usage": dict(_USAGE),
        }
        return ChatResult(raw=raw, usage=Usage(10, 5))

    async def stream(
        self, messages: list[Message], model: str, /, **params: Any
    ) -> AsyncIterator[Chunk]:
        base = {"id": self._id, "object": "chat.completion.chunk", "model": model}
        steps: list[tuple[dict[str, Any], str | None]] = [
            ({"role": "assistant", "content": ""}, None),
            *(
                ({"content": w}, None)
                for w in self._text.replace(" ", " \0").split("\0")
            ),
            ({}, "stop"),
        ]
        for delta, finish in steps:
            choice = {"index": 0, "delta": delta, "finish_reason": finish}
            yield {**base, "choices": [choice]}
        yield {**base, "choices": [], "usage": dict(_USAGE)}
