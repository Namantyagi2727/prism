from typing import Any

from prism.core.streaming import ReplyBuilder, reply_to_chunks


def _chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return {"id": "c1", "created": 1, "model": "m", "choices": [choice]}


def _build(chunks: list[dict[str, Any]]) -> ReplyBuilder:
    builder = ReplyBuilder()
    for chunk in chunks:
        builder.add(chunk)
    return builder


def test_text_is_joined() -> None:
    builder = _build(
        [
            _chunk({"role": "assistant", "content": ""}),
            _chunk({"content": "Hel"}),
            _chunk({"content": "lo"}),
            _chunk({}, "stop"),
            {"id": "c1", "choices": [], "usage": {"prompt_tokens": 3}},
        ]
    )
    reply = builder.reply()
    assert reply is not None
    assert reply["object"] == "chat.completion"
    assert reply["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello"},
            "finish_reason": "stop",
        }
    ]
    assert reply["usage"] == {"prompt_tokens": 3}


def test_tool_calls_are_joined_by_index() -> None:
    def call(index: int, **rest: Any) -> dict[str, Any]:
        return _chunk({"tool_calls": [{"index": index, **rest}]})

    builder = _build(
        [
            _chunk({"role": "assistant", "content": None}),
            call(0, id="a", type="function", function={"name": "f", "arguments": ""}),
            call(0, function={"arguments": '{"x":'}),
            call(0, function={"arguments": "1}"}),
            call(1, id="b", type="function", function={"name": "g", "arguments": "{}"}),
            _chunk({}, "tool_calls"),
        ]
    )
    reply = builder.reply()
    assert reply is not None
    assert reply["choices"][0]["message"] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "a",
                "type": "function",
                "function": {"name": "f", "arguments": '{"x":1}'},
            },
            {
                "id": "b",
                "type": "function",
                "function": {"name": "g", "arguments": "{}"},
            },
        ],
    }


def test_a_reply_it_cannot_rebuild_exactly_is_not_rebuilt() -> None:
    unfinished = _build([_chunk({"content": "Hel"})])
    assert unfinished.reply() is None
    logprobs = _chunk({"content": "a"}, "stop")
    logprobs["choices"][0]["logprobs"] = {"content": []}
    assert _build([logprobs]).reply() is None
    assert _build([_chunk({"audio": {"data": "x"}}, "stop")]).reply() is None


def test_a_reply_survives_being_split_and_rebuilt() -> None:
    tool_calls = [
        {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    ]
    reply = {
        "id": "c1",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "hi",
                    "tool_calls": tool_calls,
                },
                "finish_reason": "tool_calls",
                "native_finish_reason": "tool_use",
            }
        ],
        "usage": {"prompt_tokens": 3},
    }
    assert _build(list(reply_to_chunks(reply))).reply() == reply
