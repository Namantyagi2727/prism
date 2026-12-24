"""Translates between the OpenAI chat format and Claude's Messages API.

https://platform.claude.com/docs/en/api/messages/create

Prism refuses what can't be expressed. What a particular model won't accept,
such as a forced tool call, is left to the API, whose error says so clearly.
"""

import json
import re
import time
from collections.abc import Iterator, Mapping
from typing import Any

from prism.providers.base import (
    NO_EFFECT,
    Chunk,
    Message,
    UnsupportedFeature,
    Usage,
    sort_params,
)

NAME = "anthropic"
# Claude needs a limit and OpenAI doesn't, so this is used when the app sets none.
DEFAULT_MAX_TOKENS = 16_000
_CACHE = {"type": "ephemeral"}  # kept for 5 minutes, renewed on every use
_DATA_URL = re.compile(r"data:([\w/+.-]+);base64,(.*)", re.DOTALL)
_EFFORTS = ("low", "medium", "high", "xhigh", "max")
# These only take system messages at the start. Newer models take them later too,
# so name the ones that don't. Checked 2026-12-22:
# https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages
_NO_LATER_SYSTEM = frozenset(
    {"claude-haiku-4-5", "claude-haiku-4-5-20251001", "claude-sonnet-5"}
)

_SUPPORTED = frozenset(
    {
        "max_completion_tokens",
        "max_tokens",
        "parallel_tool_calls",
        "reasoning_effort",
        "response_format",
        "stop",
        "tool_choice",
        "tools",
        "user",
    }
)
# Claude always samples at temperature 1 and rejects the field, even at 1.
_NO_EFFECT = {**NO_EFFECT, "temperature": 1}

_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
    # All of these mean the reply is incomplete and shouldn't be acted on.
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "pause_turn": "length",
    "schema_enforcement_failed": "length",
}


def _unsupported(field: str, why: str = "") -> UnsupportedFeature:
    return UnsupportedFeature(NAME, field, why)


def _only(what: str, value: Mapping[str, Any], allowed: set[str]) -> None:
    """Refuse keys that would otherwise be lost. Empty values carry nothing."""
    for key, item in value.items():
        if key not in allowed and item not in (None, [], {}, ""):
            raise _unsupported(f"{what}.{key}")


# --- request ------------------------------------------------------------------


def _content_blocks(content: Any) -> list[dict[str, Any]]:
    if content is None or content == "":
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    blocks: list[dict[str, Any]] = []
    for part in content:
        kind = part.get("type")
        if kind == "text":
            _only("content", part, {"type", "text"})
            if part["text"]:
                blocks.append({"type": "text", "text": part["text"]})
        elif kind == "refusal":
            blocks.append({"type": "text", "text": part["refusal"]})
        elif kind == "image_url":
            image = part["image_url"]
            if image.get("detail") not in (None, "auto"):
                raise _unsupported("image_url.detail")
            url = image["url"]
            if inline := _DATA_URL.fullmatch(url):
                source = {
                    "type": "base64",
                    "media_type": inline[1],
                    "data": inline[2],
                }
            else:
                source = {"type": "url", "url": url}
            blocks.append({"type": "image", "source": source})
        else:
            raise _unsupported(f"content type {kind}")
    return blocks


def _tool_use(call: dict[str, Any]) -> dict[str, Any]:
    if call.get("type", "function") != "function":
        raise _unsupported(f"tool call type {call.get('type')}")
    function = call["function"]
    try:
        arguments = json.loads(function.get("arguments") or "{}")
        # Python also reads NaN and half an emoji, which can't be sent on.
        json.dumps(arguments, allow_nan=False, ensure_ascii=False).encode()
    except ValueError as exc:
        raise _unsupported("tool_calls.arguments", "they aren't valid JSON") from exc
    if not isinstance(arguments, dict):
        raise _unsupported("tool_calls.arguments", "they aren't a JSON object")
    return {
        "type": "tool_use",
        "id": call["id"],
        "name": function["name"],
        "input": arguments,
    }


def _place_system(held: list[dict[str, Any]], out: list[dict[str, Any]]) -> None:
    """Add the system text held back so far, as one message."""
    if not held:
        return
    if out[-1]["role"] != "user":
        raise _unsupported(
            "a later system message", "it needs a user message or tool result before it"
        )
    out.append({"role": "system", "content": [*held]})
    held.clear()


def _messages(
    messages: list[Message], model: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split off the opening system prompt and translate the rest in order.

    Claude takes a later system message only after a user turn and before a reply
    or the end, so each one waits for the user turns around it to finish. Where it
    lands never depends on what follows the reply, which keeps the cache matching.
    https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages
    """
    system: list[dict[str, Any]] = []
    held: list[dict[str, Any]] = []  # later system text waiting for its place
    out: list[dict[str, Any]] = []
    for message in messages:
        role = message["role"]
        if role == "tool":
            result = {
                "type": "tool_result",
                "tool_use_id": message["tool_call_id"],
                "content": _content_blocks(message.get("content")),
            }
            # Results of calls made together have to arrive together.
            if out and out[-1]["role"] == "user" and out[-1].get("_results"):
                out[-1]["content"].append(result)
            else:
                out.append({"role": "user", "content": [result], "_results": True})
            continue

        allowed = {"role", "content"}
        if role == "assistant":
            allowed |= {"tool_calls", "refusal"}
        _only("messages", message, allowed)
        blocks = _content_blocks(message.get("content"))
        if role in ("system", "developer"):
            if blocks and out and model in _NO_LATER_SYSTEM:
                raise _unsupported(
                    "a later system message", f"{model} only takes them at the start"
                )
            (held if out else system).extend(blocks)
            continue
        if role == "assistant":
            if message.get("refusal"):
                blocks.append({"type": "text", "text": message["refusal"]})
            blocks += [_tool_use(c) for c in message.get("tool_calls") or []]
        elif role != "user":
            raise _unsupported(f"role {role}")
        if blocks:
            if role == "assistant":
                _place_system(held, out)
            out.append({"role": role, "content": blocks})
    if not out:
        raise _unsupported("messages", "there's nothing to send but system messages")
    _place_system(held, out)
    for message in out:
        message.pop("_results", None)
    return system, out


def _tool(tool: dict[str, Any]) -> dict[str, Any]:
    if tool.get("type") != "function":
        raise _unsupported(f"tool type {tool.get('type')}")
    function = tool["function"]
    _only("tools", function, {"name", "description", "parameters", "strict"})
    out = {
        "name": function["name"],
        "input_schema": function.get("parameters")
        or {"type": "object", "properties": {}},
    }
    if function.get("description"):
        out["description"] = function["description"]
    if function.get("strict"):
        out["strict"] = True
    return out


def _tool_choice(choice: Any, parallel: bool) -> dict[str, Any]:
    if choice is None or isinstance(choice, str):
        kinds = {None: "auto", "auto": "auto", "none": "none", "required": "any"}
        if choice not in kinds:
            raise _unsupported(f"tool_choice {choice}")
        out: dict[str, Any] = {"type": kinds[choice]}
    elif choice.get("type") == "function":
        out = {"type": "tool", "name": choice["function"]["name"]}
    else:
        raise _unsupported(f"tool_choice type {choice.get('type')}")
    if not parallel and out["type"] != "none":
        out["disable_parallel_tool_use"] = True
    return out


def _output_config(params: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    effort = params.get("reasoning_effort")
    if effort is not None:
        if effort not in _EFFORTS:
            raise _unsupported(f"reasoning_effort {effort}")
        out["effort"] = effort
    wanted = params.get("response_format") or {"type": "text"}
    if wanted["type"] == "json_schema":
        out["format"] = {
            "type": "json_schema",
            "schema": wanted["json_schema"]["schema"],
        }
    elif wanted["type"] != "text":
        raise _unsupported(
            f"response_format {wanted['type']}", "use json_schema instead"
        )
    return out


def to_request(
    messages: list[Message], model: str, params: Mapping[str, Any]
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """The Messages API request, and any labels it leaves out."""
    given, ignored = sort_params(NAME, params, _SUPPORTED, _NO_EFFECT)
    system, translated = _messages(messages, model)
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": given.get("max_completion_tokens")
        or given.get("max_tokens")
        or DEFAULT_MAX_TOKENS,
        "messages": translated,
        # Caches everything up to the newest message, moving along as the chat
        # grows. The API skips prompts too short to cache.
        "cache_control": _CACHE,
    }
    if system:
        # Its own entry, so chats that share a system prompt share the saving.
        body["system"] = [*system[:-1], {**system[-1], "cache_control": _CACHE}]
    if given.get("tools"):
        body["tools"] = [_tool(t) for t in given["tools"]]
        parallel = given.get("parallel_tool_calls") is not False
        if given.get("tool_choice") is not None or not parallel:
            body["tool_choice"] = _tool_choice(given.get("tool_choice"), parallel)
    if stop := given.get("stop"):
        body["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
    if given.get("user"):
        body["metadata"] = {"user_id": given["user"]}
    if output_config := _output_config(given):
        body["output_config"] = output_config
    return body, ignored


# --- reply --------------------------------------------------------------------


def to_usage(usage: Mapping[str, Any]) -> Usage:
    # Claude counts cached tokens separately. OpenAI's prompt_tokens includes them.
    read = usage.get("cache_read_input_tokens") or 0
    written = usage.get("cache_creation_input_tokens") or 0
    return Usage(
        prompt_tokens=(usage.get("input_tokens") or 0) + read + written,
        completion_tokens=usage.get("output_tokens") or 0,
        cache_read_tokens=read,
        cache_write_tokens=written,
    )


def _openai_usage(usage: Usage) -> dict[str, Any]:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": usage.cache_read_tokens,
            "cache_write_tokens": usage.cache_write_tokens,
        },
    }


def _finish(stop_reason: str | None) -> dict[str, Any]:
    return {
        "finish_reason": _FINISH_REASONS.get(stop_reason or "", "stop"),
        # Several of Claude's reasons share one of OpenAI's, so keep the original.
        "native_finish_reason": stop_reason,
    }


def to_reply(message: Mapping[str, Any]) -> tuple[dict[str, Any], Usage]:
    text = "".join(b["text"] for b in message["content"] if b["type"] == "text")
    calls = [
        {
            "id": b["id"],
            "type": "function",
            "function": {"name": b["name"], "arguments": json.dumps(b["input"])},
        }
        for b in message["content"]
        if b["type"] == "tool_use"
    ]
    reply: dict[str, Any] = {"role": "assistant", "content": text or None}
    if calls:
        reply["tool_calls"] = calls
    usage = to_usage(message["usage"])
    raw = {
        "id": message["id"],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": message["model"],
        "choices": [
            {"index": 0, "message": reply, **_finish(message.get("stop_reason"))}
        ],
        "usage": _openai_usage(usage),
    }
    return raw, usage


class StreamTranslator:
    """Turns Claude's stream events into OpenAI chunks, one stream each."""

    def __init__(self) -> None:
        self._base: dict[str, Any] = {}
        self._usage: dict[str, Any] = {}
        self._stop_reason: str | None = None
        self._calls = 0
        self._call_block: int | None = None  # the open tool_use block
        self._call_has_arguments = False

    def _chunk(self, delta: dict[str, Any], **choice: Any) -> Chunk:
        choices = [{"index": 0, "delta": delta, "finish_reason": None, **choice}]
        return {**self._base, "choices": choices}

    def _arguments(self, text: str) -> Chunk:
        call = {"index": self._calls - 1, "function": {"arguments": text}}
        return self._chunk({"tool_calls": [call]})

    def feed(self, event: Mapping[str, Any]) -> Iterator[Chunk]:
        kind = event["type"]
        if kind == "message_start":
            message = event["message"]
            self._base = {
                "id": message["id"],
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": message["model"],
            }
            self._usage = dict(message.get("usage") or {})
            # What the prompt cost is known from here on, so pass it along now
            # in case the app hangs up before the end.
            yield {
                **self._chunk({"role": "assistant", "content": ""}),
                "usage": _openai_usage(to_usage(self._usage)),
            }
        elif kind == "content_block_start":
            block = event["content_block"]
            if block["type"] == "tool_use":
                self._calls += 1
                self._call_block = event["index"]
                self._call_has_arguments = False
                call = {
                    "index": self._calls - 1,
                    "id": block["id"],
                    "type": "function",
                    "function": {"name": block["name"], "arguments": ""},
                }
                yield self._chunk({"tool_calls": [call]})
        elif kind == "content_block_delta":
            delta = event["delta"]
            if delta["type"] == "text_delta":
                yield self._chunk({"content": delta["text"]})
            elif delta["type"] == "input_json_delta" and delta["partial_json"]:
                self._call_has_arguments = True
                yield self._arguments(delta["partial_json"])
            elif delta["type"] == "thinking_delta" and delta.get("estimated_tokens"):
                thought = delta["estimated_tokens"]
                yield {**self._base, "choices": [], "thinking_tokens": thought}
        elif kind == "content_block_stop":
            if event["index"] == self._call_block and not self._call_has_arguments:
                yield self._arguments("{}")  # a tool that takes no arguments
        elif kind == "message_delta":
            self._stop_reason = event["delta"].get("stop_reason") or self._stop_reason
            # These counts are running totals, not additions.
            latest = event.get("usage") or {}
            self._usage.update({k: v for k, v in latest.items() if v is not None})
        elif kind == "message_stop":
            yield self._chunk({}, **_finish(self._stop_reason))
            usage = _openai_usage(to_usage(self._usage))
            yield {**self._base, "choices": [], "usage": usage}
