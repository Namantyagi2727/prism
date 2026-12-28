"""A local stand-in for the Claude Messages API.

Returns the response shapes from the official docs and enforces the rules a
wrong request would trip over, so the provider can be tested without a key:

  https://platform.claude.com/docs/en/api/messages/create
  https://platform.claude.com/docs/en/build-with-claude/streaming
  https://platform.claude.com/docs/en/build-with-claude/prompt-caching
  https://platform.claude.com/docs/en/api/errors
  https://platform.claude.com/docs/en/build-with-claude/thinking/reference/blocks

It has no model. Token counts are the length of the JSON divided by four.
create_app(write=...) lets something else, such as a local model, find the words.
Put a command in the last user message to get a particular outcome:
[[status:529]], [[refuse]], [[cutoff]], [[break]] (fails mid-stream),
[[slow:2]] (seconds before answering), [[drop]] (cuts the connection mid-stream),
[[spend-limit]], [[bad-schema]], [[web-page]] (what a broken proxy sends),
[[think:20]] (seconds of silent thinking in a stream, 10 tokens each 0.1 s).
"""

import asyncio
import hashlib
import json
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

KEY = "stand-in-key"
THINKING_COUNT = "thinking-token-count-2026-05-13"
CACHE_LIFETIME_S = 300
MIN_CACHED_TOKENS = 512
LOOKBACK_BLOCKS = 20

# Given the system text, the messages as plain text and max_tokens, returns the
# reply and whether max_tokens cut it short.
Writer = Callable[[str, list[dict[str, str]], int], Awaitable[tuple[str, bool]]]

_FIELDS = {
    "model",
    "max_tokens",
    "messages",
    "system",
    "tools",
    "tool_choice",
    "stop_sequences",
    "stream",
    "metadata",
    "output_config",
    "thinking",
    "cache_control",
}
_NO_FORCED_TOOLS = ("claude-opus-5-6", "claude-sonnet-5-6", "claude-fable-5-2")
_NO_MIDCHAT_SYSTEM = (
    "claude-haiku-4-5",
    "claude-haiku-4-5-20251001",
    "claude-sonnet-5",
)
_SPEND_LIMIT = (
    "You have reached your specified API usage limits. "
    "You will regain access on 2027-01-01 at 00:00 UTC."
)
_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    402: "billing_error",
    404: "not_found_error",
    429: "rate_limit_error",
    500: "api_error",
    529: "overloaded_error",
}


class Rejected(Exception):
    def __init__(self, status: int, message: str) -> None:
        self.status = status
        self.message = message


def _error(status: int, message: str) -> dict[str, Any]:
    kind = _ERROR_TYPES.get(status, "api_error")
    return {
        "type": "error",
        "error": {"type": kind, "message": message},
        "request_id": "req_standin",
    }


def _blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return list(content)


def _tokens(value: Any) -> int:
    return max(len(json.dumps(value)) // 4, 1)


def _check(body: dict[str, Any]) -> None:
    for field in ("temperature", "top_p", "top_k"):
        if field in body:
            raise Rejected(400, f"{field}: Extra inputs are not permitted")
    for field in body.keys() - _FIELDS:
        raise Rejected(400, f"{field}: Extra inputs are not permitted")
    for field in ("model", "max_tokens", "messages"):
        if not body.get(field):
            raise Rejected(400, f"{field}: Field required")
    if not body["model"].startswith("claude-"):
        raise Rejected(404, f"model: {body['model']}")
    choice = (body.get("tool_choice") or {}).get("type")
    if choice and not body.get("tools"):
        raise Rejected(400, "tool_choice may only be specified while providing tools")
    if choice in ("any", "tool") and body["model"] in _NO_FORCED_TOOLS:
        raise Rejected(
            400, 'tool_choice: type "tool" and "any" are not supported for this model.'
        )
    if body["messages"][0]["role"] != "user":
        raise Rejected(400, "messages: first message must use the user role")

    roles = [m["role"] for m in body["messages"]]
    for i, role in enumerate(roles):
        if role != "system":
            continue
        if body["model"] in _NO_MIDCHAT_SYSTEM:
            raise Rejected(400, "role 'system' is not supported on this model")
        after = next((r for r in roles[i:] if r != "system"), None)
        before = next((r for r in roles[i::-1] if r != "system"), None)
        if before != "user" or after == "user":
            raise Rejected(400, f"messages.{i}: system message in an invalid position")

    waiting: set[str] = set()
    for i, message in enumerate(body["messages"]):
        if message["role"] not in ("user", "assistant", "system"):
            raise Rejected(400, f"messages.{i}.role: unexpected value")
        blocks = _blocks(message["content"])
        for block in blocks:
            if block["type"] == "text" and not block["text"]:
                raise Rejected(400, "messages: text content blocks must be non-empty")
        answered = {b["tool_use_id"] for b in blocks if b["type"] == "tool_result"}
        if waiting - answered:
            raise Rejected(
                400,
                f"messages.{i}: `tool_use` ids were found without `tool_result` "
                "blocks immediately after",
            )
        if answered - waiting:
            raise Rejected(400, f"messages.{i}: unexpected `tool_use_id`")
        waiting = {b["id"] for b in blocks if b["type"] == "tool_use"}


class _Cache:
    """Prefix cache: a request reads the longest prefix an earlier one wrote."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], float] = {}

    def usage(self, body: dict[str, Any], now: float) -> dict[str, int]:
        blocks: list[Any] = list(body.get("tools") or [])
        breakpoints: set[int] = set()
        for block in _blocks(body.get("system") or []):
            blocks.append(["system", _bare(block)])
            if "cache_control" in block:
                breakpoints.add(len(blocks) - 1)
        for message in body["messages"]:
            for block in _blocks(message["content"]):
                blocks.append([message["role"], _bare(block)])
                if "cache_control" in block:
                    breakpoints.add(len(blocks) - 1)
        if "cache_control" in body:
            breakpoints.add(len(blocks) - 1)

        hashes, sizes, running, total = [], [], hashlib.sha256(), 0
        for block in blocks:
            running.update(json.dumps(block, sort_keys=True).encode())
            hashes.append((body["model"], running.hexdigest()))
            total += _tokens(block)
            sizes.append(total)

        read = 0
        for point in breakpoints:
            for i in range(point, max(point - LOOKBACK_BLOCKS, -1), -1):
                if self._entries.get(hashes[i], 0) > now:
                    self._entries[hashes[i]] = now + CACHE_LIFETIME_S
                    read = max(read, sizes[i])
                    break
        written_to = read
        for point in breakpoints:
            if sizes[point] >= MIN_CACHED_TOKENS:
                self._entries[hashes[point]] = now + CACHE_LIFETIME_S
                written_to = max(written_to, sizes[point])
        return {
            "input_tokens": total - written_to,
            "cache_read_input_tokens": read,
            "cache_creation_input_tokens": written_to - read,
        }


def _bare(block: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in block.items() if k != "cache_control"}


def _sample(schema: dict[str, Any]) -> Any:
    kind = schema.get("type")
    if kind == "object":
        return {k: _sample(v) for k, v in schema.get("properties", {}).items()}
    return {"integer": 1, "number": 1, "boolean": True, "array": []}.get(
        str(kind), "Paris"
    )


def _reply(body: dict[str, Any], text: str) -> tuple[list[dict[str, Any]], str]:
    last = _blocks(body["messages"][-1]["content"])
    if "[[refuse]]" in text:
        return [], "refusal"
    if "[[bad-schema]]" in text:
        return [{"type": "text", "text": '{"ci'}], "schema_enforcement_failed"
    if "[[cutoff]]" in text:
        return [{"type": "text", "text": "This answer stops"}], "max_tokens"
    results = [b for b in last if b["type"] == "tool_result"]
    if results:
        said = "".join(b["text"] for b in _blocks(results[0]["content"]))
        return [{"type": "text", "text": f"The tool said: {said}"}], "end_turn"
    if body.get("tools") and (body.get("tool_choice") or {}).get("type") != "none":
        tool = body["tools"][0]
        call = {
            "type": "tool_use",
            "id": "toolu_standin_1",
            "name": tool["name"],
            "input": _sample(tool["input_schema"]),
        }
        return [{"type": "text", "text": "Let me check."}, call], "tool_use"
    fmt = (body.get("output_config") or {}).get("format")
    if fmt:
        return [{"type": "text", "text": json.dumps(_sample(fmt["schema"]))}], (
            "end_turn"
        )
    # Models that think send a thinking block first, empty by default.
    thinking = {"type": "thinking", "thinking": "", "signature": "standin"}
    answer = {"type": "text", "text": "Hello from the Claude stand-in."}
    return [thinking, answer], "end_turn"


def _as_text(block: dict[str, Any]) -> str:
    if block["type"] == "tool_use":
        return f"[Called {block['name']} with {json.dumps(block['input'])}]"
    if block["type"] == "tool_result":
        result = "".join(b.get("text", "") for b in _blocks(block.get("content") or []))
        return f"[Result: {result}]"
    return str(block.get("text", ""))


async def _written(
    write: Writer, body: dict[str, Any]
) -> tuple[list[dict[str, Any]], str]:
    def text(content: Any) -> str:
        return "\n".join(map(_as_text, _blocks(content)))

    messages = [
        {"role": m["role"], "content": text(m["content"])} for m in body["messages"]
    ]
    said, cut_off = await write(
        text(body.get("system") or []), messages, body["max_tokens"]
    )
    content = [{"type": "text", "text": said}] if said else []
    return content, "max_tokens" if cut_off else "end_turn"


async def _events(
    message: dict[str, Any],
    broken: bool,
    dropped: bool,
    thinks: int = 0,
    counted: bool = False,
) -> AsyncIterator[str]:
    def event(name: str, data: dict[str, Any]) -> str:
        return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n"

    usage = message["usage"]
    yield event(
        "message_start",
        {
            "message": {
                **message,
                "content": [],
                "stop_reason": None,
                "usage": {**usage, "output_tokens": 1},
            }
        },
    )
    yield event("ping", {})
    for i, block in enumerate(message["content"]):
        if block["type"] == "tool_use":
            start: dict[str, Any] = {**block, "input": {}}
            raw = json.dumps(block["input"]) if block["input"] else ""
            half = len(raw) // 2
            deltas = [
                {"type": "input_json_delta", "partial_json": piece}
                for piece in ("", raw[:half], raw[half:])
            ]
        elif block["type"] == "thinking":
            start = {"type": "thinking", "thinking": "", "signature": ""}
            deltas = [
                {"type": "thinking_delta", "thinking": ""},
                {"type": "signature_delta", "signature": block["signature"]},
            ]
        else:
            start = {"type": "text", "text": ""}
            deltas = [
                {"type": "text_delta", "text": piece}
                for piece in re.findall(r"\S+\s*", block["text"])
            ]
        yield event("content_block_start", {"index": i, "content_block": start})
        for _ in range(thinks if block["type"] == "thinking" else 0):
            silent: dict[str, Any] = {"type": "thinking_delta", "thinking": ""}
            if counted:
                silent["estimated_tokens"] = 10
            yield event("content_block_delta", {"index": i, "delta": silent})
            await asyncio.sleep(0.1)
        for n, delta in enumerate(deltas):
            if dropped and block["type"] == "text" and n == 2:
                raise ConnectionError("dropped, as the test asked")
            if broken and block["type"] == "text" and n == 2:
                yield f"event: error\ndata: {json.dumps(_error(529, 'Overloaded'))}\n\n"
                return
            yield event("content_block_delta", {"index": i, "delta": delta})
            await asyncio.sleep(0)
        yield event("content_block_stop", {"index": i})
    yield event(
        "message_delta",
        {
            "delta": {"stop_reason": message["stop_reason"], "stop_sequence": None},
            "usage": {"output_tokens": usage["output_tokens"]},
        },
    )
    yield event("message_stop", {})


def create_app(
    clock: Callable[[], float] = time.time, write: Writer | None = None
) -> FastAPI:
    app = FastAPI()
    app.state.requests = []  # every request body, oldest first
    cache = _Cache()

    @app.post("/v1/messages")
    async def messages(request: Request) -> Response:
        sent_key = request.headers.get("x-api-key") or request.headers.get(
            "authorization", ""
        ).removeprefix("Bearer ")
        body = await request.json()
        app.state.requests.append(body)
        last = _blocks((body.get("messages") or [{"content": ""}])[-1]["content"])
        text = " ".join(b["text"] for b in last if b["type"] == "text")
        try:
            if sent_key != KEY:
                raise Rejected(401, "invalid x-api-key")
            if not request.headers.get("anthropic-version"):
                raise Rejected(400, "anthropic-version: header is required")
            if forced := re.search(r"\[\[status:(\d+)\]\]", text):
                raise Rejected(int(forced[1]), "Asked for by the test")
            if "[[spend-limit]]" in text:
                raise Rejected(400, _SPEND_LIMIT)
            if "[[web-page]]" in text:
                return HTMLResponse("<h1>Sign in</h1>")
            _check(body)
        except Rejected as exc:
            return JSONResponse(_error(exc.status, exc.message), exc.status)
        if slow := re.search(r"\[\[slow:([\d.]+)\]\]", text):
            await asyncio.sleep(float(slow[1]))

        if write is None:
            content, stop_reason = _reply(body, text)
        else:
            try:
                content, stop_reason = await _written(write, body)
            except Exception as exc:
                return JSONResponse(_error(500, f"The writer failed: {exc}"), 500)
        think = re.search(r"\[\[think:([\d.]+)\]\]", text)
        thinks = round(float(think[1]) * 10) if think else 0
        message = {
            "id": "msg_standin",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "stop_details": None,
            "usage": {
                **cache.usage(body, clock()),
                "output_tokens": _tokens(content) + thinks * 10,
            },
        }
        if body.get("stream"):
            return StreamingResponse(
                _events(
                    message,
                    "[[break]]" in text,
                    "[[drop]]" in text,
                    thinks,
                    THINKING_COUNT in request.headers.get("anthropic-beta", ""),
                ),
                media_type="text/event-stream",
            )
        return JSONResponse(message)

    return app
