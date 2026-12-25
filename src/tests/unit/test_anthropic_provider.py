"""The Claude provider against the local stand-in (tests/standins/claude.py).

Shapes and rules follow the public docs. None of this proves the real API
works: `python scripts/check_dropin.py --live` does that.
"""

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest

from prism.providers.anthropic_format import to_request
from prism.providers.anthropic_provider import AnthropicProvider
from prism.providers.base import ProviderError, UnsupportedFeature
from tests.standins import claude
from tests.standins.server import serve

MODEL = "claude-opus-5-6"
USER = [{"role": "user", "content": "hi"}]
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
NO_ARGUMENTS = {"type": "function", "function": {"name": "ping"}}


@pytest.fixture(scope="module")
def address() -> Iterator[str]:
    with serve(claude.create_app()) as url:
        yield url


@pytest.fixture
async def provider(address: str) -> AsyncIterator[AnthropicProvider]:
    p = AnthropicProvider(claude.KEY, address)
    yield p
    await p.close()


def _say(text: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": text}]


def _joined(chunks: list[dict[str, Any]]) -> str:
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    return "".join(d.get("content") or "" for d in deltas)


def _arguments(chunks: list[dict[str, Any]]) -> str:
    out = ""
    for c in chunks:
        for call in (
            (c["choices"][0]["delta"].get("tool_calls") or []) if c["choices"] else []
        ):
            out += call["function"].get("arguments") or ""
    return out


# --- replies ---


async def test_reply_has_the_openai_shape(provider: AnthropicProvider) -> None:
    result = await provider.chat(USER, MODEL)
    choice = result.raw["choices"][0]
    assert result.raw["object"] == "chat.completion"
    assert result.raw["model"] == MODEL
    assert choice["message"] == {
        "role": "assistant",
        "content": "Hello from the Claude stand-in.",
    }
    assert choice["finish_reason"] == "stop"


async def test_tool_call_and_its_result_round_trip(provider: AnthropicProvider) -> None:
    first = await provider.chat(USER, MODEL, tools=[WEATHER])
    choice = first.raw["choices"][0]
    call = choice["message"]["tool_calls"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}

    history = [
        *USER,
        choice["message"],
        {"role": "tool", "tool_call_id": call["id"], "content": "Sunny"},
    ]
    second = await provider.chat(history, MODEL, tools=[WEATHER])
    assert second.raw["choices"][0]["message"]["content"] == "The tool said: Sunny"


@pytest.mark.parametrize(
    ("command", "finish", "native"),
    [
        ("[[refuse]]", "content_filter", "refusal"),
        ("[[cutoff]]", "length", "max_tokens"),
    ],
)
async def test_stop_reasons(
    provider: AnthropicProvider, command: str, finish: str, native: str
) -> None:
    choice = (await provider.chat(_say(command), MODEL)).raw["choices"][0]
    assert (choice["finish_reason"], choice["native_finish_reason"]) == (finish, native)
    chunks = [c async for c in provider.stream(_say(command), MODEL)]
    last = chunks[-2]["choices"][0]
    assert (last["finish_reason"], last["native_finish_reason"]) == (finish, native)


async def test_structured_output(provider: AnthropicProvider) -> None:
    schema = {"type": "object", "properties": {"city": {"type": "string"}}}
    fmt = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
    result = await provider.chat(USER, MODEL, response_format=fmt)
    assert json.loads(result.raw["choices"][0]["message"]["content"]) == {
        "city": "Paris"
    }


# --- streaming ---


async def test_stream_matches_the_plain_reply(provider: AnthropicProvider) -> None:
    chunks = [c async for c in provider.stream(USER, MODEL)]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert _joined(chunks) == "Hello from the Claude stand-in."
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"]["completion_tokens"] > 1
    assert {c["object"] for c in chunks} == {"chat.completion.chunk"}


async def test_streamed_tool_call(provider: AnthropicProvider) -> None:
    chunks = [c async for c in provider.stream(USER, MODEL, tools=[WEATHER])]
    assert json.loads(_arguments(chunks)) == {"city": "Paris"}
    assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"


async def test_streamed_tool_call_without_arguments_is_still_json(
    provider: AnthropicProvider,
) -> None:
    chunks = [c async for c in provider.stream(USER, MODEL, tools=[NO_ARGUMENTS])]
    assert _arguments(chunks) == "{}"


async def test_silent_thinking_is_counted_while_it_happens(
    provider: AnthropicProvider,
) -> None:
    chunks = [c async for c in provider.stream(_say("[[think:0.3]]"), MODEL)]
    assert [c["thinking_tokens"] for c in chunks if "thinking_tokens" in c] == [10] * 3
    # What the app is charged for is still the provider's own count.
    assert chunks[-1]["usage"]["completion_tokens"] > 30


async def test_error_partway_through_a_stream(provider: AnthropicProvider) -> None:
    seen = []
    with pytest.raises(ProviderError) as exc:
        async for chunk in provider.stream(_say("[[break]]"), MODEL):
            seen.append(chunk)
    assert _joined(seen).startswith("Hello from")
    assert exc.value.down


async def test_connection_dropped_partway(provider: AnthropicProvider) -> None:
    with pytest.raises(ProviderError) as exc:
        async for _ in provider.stream(_say("[[drop]]"), MODEL):
            pass
    assert exc.value.down


# --- caching ---


async def test_cache_writes_then_reads_are_reported(
    provider: AnthropicProvider,
) -> None:
    history = _say("A long opening message. " * 200)
    first = (await provider.chat(history, MODEL)).usage
    history += [{"role": "assistant", "content": "ok"}, *_say("next")]
    second = (await provider.chat(history, MODEL)).usage
    assert first is not None and second is not None
    assert first.cache_write_tokens > 1000 and first.cache_read_tokens == 0
    assert second.cache_read_tokens == first.cache_write_tokens
    assert second.prompt_tokens > second.cache_read_tokens


async def test_cached_tokens_are_part_of_prompt_tokens(
    provider: AnthropicProvider,
) -> None:
    history = _say("Another long opening message. " * 200)
    await provider.chat(history, MODEL)
    result = await provider.chat(history, MODEL)
    usage = result.raw["usage"]
    assert usage["prompt_tokens_details"]["cached_tokens"] > 1000
    assert usage["prompt_tokens"] >= usage["prompt_tokens_details"]["cached_tokens"]


# --- errors ---


@pytest.mark.parametrize(
    ("status", "rejected", "down"),
    [(400, True, False), (404, False, False), (429, False, False), (529, False, True)],
)
@pytest.mark.parametrize("streamed", [False, True])
async def test_api_errors(
    provider: AnthropicProvider, status: int, rejected: bool, down: bool, streamed: bool
) -> None:
    messages = _say(f"[[status:{status}]]")
    with pytest.raises(ProviderError) as exc:
        if streamed:
            await anext(provider.stream(messages, MODEL))
        else:
            await provider.chat(messages, MODEL)
    assert (exc.value.rejected, exc.value.down) == (rejected, down)


async def test_what_the_model_refuses_is_explained(provider: AnthropicProvider) -> None:
    with pytest.raises(ProviderError) as exc:
        await provider.chat(USER, MODEL, tools=[WEATHER], tool_choice="required")
    assert exc.value.rejected
    assert "not supported for this model" in str(exc.value)


@pytest.mark.parametrize("streamed", [False, True])
async def test_the_owners_spend_limit_is_not_the_apps_mistake(
    provider: AnthropicProvider, streamed: bool
) -> None:
    # The API reports a limit set in its console as a 400.
    with pytest.raises(ProviderError) as exc:
        if streamed:
            await anext(provider.stream(_say("[[spend-limit]]"), MODEL))
        else:
            await provider.chat(_say("[[spend-limit]]"), MODEL)
    assert exc.value.down and not exc.value.rejected
    assert "regain access" not in str(exc.value)


async def test_wrong_key(address: str) -> None:
    provider = AnthropicProvider("wrong", address)
    with pytest.raises(ProviderError) as exc:
        await provider.chat(USER, MODEL)
    assert exc.value.down
    assert "wrong" not in str(exc.value)


async def test_unreachable() -> None:
    with pytest.raises(ProviderError) as exc:
        await AnthropicProvider("k", "http://127.0.0.1:9").chat(USER, MODEL)
    assert exc.value.down


def test_without_a_key_it_is_not_configured() -> None:
    assert AnthropicProvider("", "http://x.test").configured is False


# --- what the request turns into ---


def test_system_prompt_moves_out_and_order_is_kept() -> None:
    body, _ = to_request(
        [
            {"role": "system", "content": "One."},
            {"role": "developer", "content": "Two."},
            *USER,
            {"role": "system", "content": "Be brief from now on."},
        ],
        MODEL,
        {},
    )
    assert [b["text"] for b in body["system"]] == ["One.", "Two."]
    assert [m["role"] for m in body["messages"]] == ["user", "system"]


def _roles(*roles: str) -> list[str]:
    messages = [{"role": r, "content": r} for r in roles]
    return [m["role"] for m in to_request(messages, MODEL, {})[0]["messages"]]


def test_a_later_system_message_goes_where_claude_accepts_it() -> None:
    # Right after a user turn, and before a reply or the end.
    assert _roles("user", "assistant", "system", "user") == [
        "user",
        "assistant",
        "user",
        "system",
    ]
    assert _roles("user", "system", "user", "assistant", "user") == [
        "user",
        "user",
        "system",
        "assistant",
        "user",
    ]


def test_a_later_system_message_with_no_place_to_go_is_refused() -> None:
    with pytest.raises(UnsupportedFeature):
        _roles("user", "assistant", "system")
    with pytest.raises(UnsupportedFeature):
        _roles("user", "assistant", "system", "assistant", "user")


async def test_a_later_system_message_works_and_is_refused_on_older_models(
    provider: AnthropicProvider,
) -> None:
    messages = [
        *USER,
        {"role": "assistant", "content": "ok"},
        {"role": "system", "content": "Be brief."},
        *USER,
    ]
    assert (await provider.chat(messages, MODEL)).raw["choices"]
    with pytest.raises(UnsupportedFeature):
        provider.check(messages, "claude-haiku-4-5", {})


def test_results_of_parallel_calls_share_one_message() -> None:
    call = {"type": "function", "function": {"name": "f", "arguments": "{}"}}
    body, _ = to_request(
        [
            *USER,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{**call, "id": "a"}, {**call, "id": "b"}],
            },
            {"role": "tool", "tool_call_id": "a", "content": "1"},
            {"role": "tool", "tool_call_id": "b", "content": "2"},
            *_say("thanks"),
        ],
        MODEL,
        {},
    )
    assert [m["role"] for m in body["messages"]] == [
        "user",
        "assistant",
        "user",
        "user",
    ]
    assert [b["tool_use_id"] for b in body["messages"][2]["content"]] == ["a", "b"]


def test_images() -> None:
    parts = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
        {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}},
    ]
    body, _ = to_request([{"role": "user", "content": parts}], MODEL, {})
    assert [b["source"] for b in body["messages"][0]["content"]] == [
        {"type": "base64", "media_type": "image/png", "data": "QUJD"},
        {"type": "url", "url": "https://x.test/a.png"},
    ]


def test_common_fields_are_translated() -> None:
    params = {
        "max_completion_tokens": 50,
        "stop": "END",
        "user": "u1",
        "reasoning_effort": "low",
        "tools": [WEATHER],
        "parallel_tool_calls": False,
        "temperature": 1,
    }
    body, ignored = to_request(USER, MODEL, params)
    assert body["max_tokens"] == 50
    assert body["stop_sequences"] == ["END"]
    assert body["metadata"] == {"user_id": "u1"}
    assert body["output_config"] == {"effort": "low"}
    assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert "temperature" not in body
    assert ignored == ()


def test_a_reply_from_the_openai_package_can_be_sent_back() -> None:
    # The package adds empty fields when an app appends the reply to its history.
    echoed = {
        "role": "assistant",
        "content": "ok",
        "refusal": None,
        "annotations": [],
        "audio": None,
        "function_call": None,
        "tool_calls": None,
    }
    body, _ = to_request([*USER, echoed, *USER], MODEL, {})
    assert body["messages"][1] == {
        "role": "assistant",
        "content": [{"type": "text", "text": "ok"}],
    }


@pytest.mark.parametrize(
    ("params", "field"),
    [
        ({"temperature": 0.2}, "temperature"),
        ({"top_p": 0.5}, "top_p"),
        ({"seed": 7}, "seed"),
        ({"n": 2}, "n"),
        ({"response_format": {"type": "json_object"}}, "response_format json_object"),
        ({"something_new": True}, "something_new"),
    ],
)
def test_fields_claude_has_no_equivalent_for(
    params: dict[str, Any], field: str
) -> None:
    with pytest.raises(UnsupportedFeature) as exc:
        to_request(USER, MODEL, params)
    assert exc.value.field == field


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user", "name": "ana", "content": "hi"},
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]},
        {"role": "user", "content": [{"type": "text", "text": "hi", "extra": 1}]},
    ],
)
def test_message_content_claude_has_no_equivalent_for(message: dict[str, Any]) -> None:
    with pytest.raises(UnsupportedFeature):
        to_request([message], MODEL, {})


@pytest.mark.parametrize(
    "arguments", ['{"x": NaN}', '{"x": 1e999}', '{"x": "\\ud83d"}', '{"\\ud83d": 1}']
)
def test_tool_arguments_that_cannot_be_sent_are_refused(arguments: str) -> None:
    call = {
        "id": "c",
        "type": "function",
        "function": {"name": "f", "arguments": arguments},
    }
    messages = [*USER, {"role": "assistant", "content": None, "tool_calls": [call]}]
    with pytest.raises(UnsupportedFeature):
        to_request(messages, MODEL, {})


@pytest.mark.parametrize("streamed", [False, True])
async def test_a_web_page_instead_of_a_reply_is_the_providers_fault(
    provider: AnthropicProvider, streamed: bool
) -> None:
    with pytest.raises((ProviderError, StopAsyncIteration)) as exc:
        if streamed:
            await anext(provider.stream(_say("[[web-page]]"), MODEL))
        else:
            await provider.chat(_say("[[web-page]]"), MODEL)
    if isinstance(exc.value, ProviderError):
        assert exc.value.down
