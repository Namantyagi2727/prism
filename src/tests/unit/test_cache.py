from typing import Any

from prism.core.cache import exact_cache_key

MESSAGES = [{"role": "user", "content": "hello"}]


def _key(
    team: str = "t1",
    model: str = "fast",
    messages: list[dict[str, Any]] = MESSAGES,
    **params: Any,
) -> str:
    return exact_cache_key(team, model, messages, params)


def test_same_inputs_produce_same_key() -> None:
    assert _key(temperature=0.7, seed=1) == _key(seed=1, temperature=0.7)


def test_anything_that_can_change_the_reply_changes_the_key() -> None:
    keys = {
        _key(),
        _key(team="t2"),
        _key(model="slow"),
        _key(messages=[{"role": "user", "content": "bye"}]),
        _key(temperature=0),
        _key(max_tokens=5),
        _key(tools=[{"type": "function"}]),
    }
    assert len(keys) == 7


def test_key_is_hex_string() -> None:
    assert len(_key()) == 64
    int(_key(), 16)  # raises ValueError if not valid hex
