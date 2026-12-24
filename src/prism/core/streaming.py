"""Turns a stream of chunks into the reply it adds up to, and back."""

from collections.abc import Iterator
from typing import Any

from prism.providers.base import Chunk

_FINISH_KEYS = ("finish_reason", "native_finish_reason")


class ReplyBuilder:
    def __init__(self) -> None:
        self.usage: dict[str, Any] | None = None
        self.characters = 0
        self.thinking_tokens = 0  # an estimate, from providers that give one
        self._base: dict[str, Any] = {}
        self._choices: dict[int, dict[str, Any]] = {}
        self._calls: dict[int, dict[int, dict[str, Any]]] = {}
        self._exact = True  # False once something came by that isn't kept

    def add(self, chunk: Chunk) -> None:
        for key, value in chunk.items():
            if key not in ("object", "choices", "usage", "thinking_tokens"):
                self._base.setdefault(key, value)
        self.thinking_tokens += chunk.get("thinking_tokens") or 0
        self.usage = chunk.get("usage") or self.usage
        for part in chunk.get("choices") or []:
            self._add_choice(part)

    def _add_choice(self, part: dict[str, Any]) -> None:
        index = part.get("index", 0)
        empty = {"role": "assistant", "content": None}
        choice = self._choices.setdefault(index, {"index": index, "message": empty})
        for key, value in part.items():
            if key in _FINISH_KEYS and value is not None:
                choice[key] = value
            elif key not in ("index", "delta", *_FINISH_KEYS) and value:
                self._exact = False
        message = choice["message"]
        for key, value in (part.get("delta") or {}).items():
            if key == "tool_calls" and value:
                calls = self._calls.setdefault(index, {})
                for call in value:
                    self._add_call(calls, call)
            elif key == "role" and value:
                message["role"] = value
            elif isinstance(value, str):
                message[key] = (message.get(key) or "") + value
                self.characters += len(value)
            elif value:
                self._exact = False

    def _add_call(self, calls: dict[int, dict[str, Any]], part: dict[str, Any]) -> None:
        call = calls.setdefault(part.get("index", 0), {"function": {"arguments": ""}})
        for key, value in part.items():
            if key not in ("index", "function") and value is not None:
                call[key] = value
        function = part.get("function") or {}
        if function.get("name"):
            call["function"]["name"] = function["name"]
        arguments = function.get("arguments") or ""
        call["function"]["arguments"] += arguments
        self.characters += len(arguments)

    @property
    def service_tier(self) -> str | None:
        return self._base.get("service_tier")

    def reply(self) -> dict[str, Any] | None:
        """The whole reply, or None if it can't be rebuilt exactly."""
        done = [c for c in self._choices.values() if "finish_reason" in c]
        if not self._exact or not done or len(done) < len(self._choices):
            return None
        choices = []
        for index, choice in sorted(self._choices.items()):
            message = dict(choice["message"])
            if calls := self._calls.get(index):
                message["content"] = message["content"] or None
                message["tool_calls"] = [calls[i] for i in sorted(calls)]
            choices.append({**choice, "message": message})
        reply = {**self._base, "object": "chat.completion", "choices": choices}
        if self.usage:
            reply["usage"] = self.usage
        return reply


def reply_to_chunks(reply: dict[str, Any]) -> Iterator[Chunk]:
    base = {k: v for k, v in reply.items() if k not in ("choices", "usage")}
    base["object"] = "chat.completion.chunk"
    for choice in reply["choices"]:
        delta = {k: v for k, v in choice["message"].items() if v not in (None, [])}
        if "tool_calls" in delta:
            delta["tool_calls"] = [
                {"index": i, **call} for i, call in enumerate(delta["tool_calls"])
            ]
        index = choice.get("index", 0)
        words = {"index": index, "delta": delta, "finish_reason": None}
        if choice.get("logprobs"):
            words["logprobs"] = choice["logprobs"]
        yield {**base, "choices": [words]}
        finish = {k: choice[k] for k in _FINISH_KEYS if k in choice}
        yield {**base, "choices": [{"index": index, "delta": {}, **finish}]}
    if reply.get("usage"):
        yield {**base, "choices": [], "usage": reply["usage"]}
