import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from prism.providers.base import ProviderError, UnsupportedFeature
from prism.providers.openai_compatible import OllamaProvider, OpenAICompatibleProvider

USER = [{"role": "user", "content": "hi"}]
REPLY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "model": "m",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 100,
        "completion_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 64},
    },
}

Handler = Callable[[httpx.Request], httpx.Response]


def _provider(
    handler: Handler, cls: type[OpenAICompatibleProvider] = OpenAICompatibleProvider
) -> OpenAICompatibleProvider:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return cls("openai", "https://example.test/v1/", "secret-key", client=client)


async def test_sends_every_field_to_the_configured_address_with_the_key() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=REPLY)

    params = {"max_tokens": 5, "tools": [{"type": "function"}], "seed": 1}
    result = await _provider(handler).chat(USER, "gpt-x", **params)

    assert str(seen[0].url) == "https://example.test/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer secret-key"
    assert json.loads(seen[0].content) == {"model": "gpt-x", "messages": USER, **params}
    assert result.raw == REPLY
    assert result.usage is not None
    assert result.usage.prompt_tokens == 100
    assert result.usage.cache_read_tokens == 64


async def test_missing_usage_is_unknown_not_zero() -> None:
    reply = {k: v for k, v in REPLY.items() if k != "usage"}
    result = await _provider(lambda r: httpx.Response(200, json=reply)).chat(USER, "m")
    assert result.usage is None


def test_without_a_key_it_is_not_configured() -> None:
    assert (
        OpenAICompatibleProvider("openai", "https://x.test/v1", "").configured is False
    )
    assert OllamaProvider("ollama", "http://localhost:11434/v1").configured is True


@pytest.mark.parametrize(
    ("status", "rejected", "down"),
    [
        (400, True, False),
        (422, True, False),
        (404, False, False),
        (401, False, True),
        (429, False, False),  # a limit one app hit mustn't stop the others
        (500, False, True),
        (503, False, True),
    ],
)
async def test_errors_say_whose_fault_they_are(
    status: int, rejected: bool, down: bool
) -> None:
    body = {"error": {"message": "the details"}}
    provider = _provider(lambda r: httpx.Response(status, json=body))
    with pytest.raises(ProviderError) as exc:
        await provider.chat(USER, "m")
    assert (exc.value.rejected, exc.value.down) == (rejected, down)
    assert ("the details" in str(exc.value)) is rejected


async def test_a_rejected_key_is_never_repeated() -> None:
    body = {"error": {"message": "Incorrect API key provided: secret-key"}}
    provider = _provider(lambda r: httpx.Response(401, json=body))
    with pytest.raises(ProviderError) as exc:
        await provider.chat(USER, "m")
    assert "secret-key" not in str(exc.value)


async def test_unreachable_provider_is_down() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(ProviderError) as exc:
        await _provider(handler).chat(USER, "m")
    assert exc.value.down


def _sse(*events: Any) -> Handler:
    body = "".join(
        f"data: {e if isinstance(e, str) else json.dumps(e, ensure_ascii=False)}\n\n"
        for e in events
    )
    return lambda r: httpx.Response(200, content=body.encode())


async def test_streams_chunks_and_asks_for_usage() -> None:
    seen: list[dict[str, Any]] = []
    # U+2028 is legal inside JSON but counts as a line break to str.splitlines.
    chunk = {"id": "c", "choices": [{"index": 0, "delta": {"content": "a\u2028b"}}]}
    usage = {"id": "c", "choices": [], "usage": {"prompt_tokens": 3}}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return _sse(chunk, usage, "[DONE]")(request)

    chunks = [c async for c in _provider(handler).stream(USER, "m", seed=1)]
    assert chunks == [chunk, usage]
    assert seen[0]["stream"] is True
    assert seen[0]["stream_options"] == {"include_usage": True}
    assert seen[0]["seed"] == 1


async def test_stream_error_status_raises_before_any_chunk() -> None:
    provider = _provider(lambda r: httpx.Response(503, json={}))
    with pytest.raises(ProviderError) as exc:
        await anext(provider.stream(USER, "m"))
    assert exc.value.down


async def test_error_event_inside_a_stream_raises() -> None:
    chunk = {"id": "c", "choices": [{"index": 0, "delta": {"content": "a"}}]}
    stream = _provider(_sse(chunk, {"error": {"message": "boom"}})).stream(USER, "m")
    assert await anext(stream) == chunk
    with pytest.raises(ProviderError):
        await anext(stream)


# --- Ollama: it ignores fields it doesn't know, so Prism has to refuse them ---


def _ollama() -> OllamaProvider:
    return OllamaProvider("ollama", "http://ollama.test/v1")


@pytest.mark.parametrize(
    ("params", "field"),
    [
        ({"tool_choice": "required"}, "tool_choice"),
        ({"logit_bias": {"1": 5}}, "logit_bias"),
        ({"n": 2}, "n"),
        ({"logprobs": True}, "logprobs"),
        ({"something_new": 1}, "something_new"),
    ],
)
def test_ollama_refuses_fields_it_would_ignore(
    params: dict[str, Any], field: str
) -> None:
    with pytest.raises(UnsupportedFeature) as exc:
        _ollama().check(USER, "m", params)
    assert exc.value.field == field
    assert field in str(exc.value)


def test_ollama_accepts_values_that_change_nothing() -> None:
    params = {"n": 1, "tool_choice": "auto", "logprobs": False, "temperature": 0.2}
    assert _ollama().check(USER, "m", params) == ()


def test_labels_that_do_not_affect_the_reply_are_reported_as_ignored() -> None:
    assert _ollama().check(USER, "m", {"user": "u1"}) == ("user",)


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user", "name": "ana", "content": "hi"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}}
            ],
        },
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]},
    ],
)
def test_ollama_refuses_message_content_it_would_ignore(
    message: dict[str, Any],
) -> None:
    with pytest.raises(UnsupportedFeature):
        _ollama().check([message], "m", {})


async def test_ollama_gets_developer_messages_as_system() -> None:
    # Ollama silently drops the developer role (checked against 0.40.4).
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=REPLY)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OllamaProvider("ollama", "http://ollama.test/v1", client=client)
    await provider.chat(
        [{"role": "developer", "content": "Be brief."}, *USER], "m", n=1
    )
    assert seen[0]["messages"][0] == {"role": "system", "content": "Be brief."}
    assert "n" not in seen[0]
    assert "authorization" not in {k.lower() for k in seen[0]}


async def test_a_field_can_be_called_self() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=REPLY)

    await _provider(handler).chat(USER, "m", **{"self": 1})
    assert seen[0]["self"] == 1
