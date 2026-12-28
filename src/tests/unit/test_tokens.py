from typing import Any

import pytest

from prism.core.tokens import at_most, count

PICTURE = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}


@pytest.mark.parametrize(
    ("content", "real"),
    [
        ("word " * 1000, 1000),
        ("\u4f60\u597d" * 1000, 2000),  # Chinese, a token for each character
        ("a1-" * 1000, 1500),  # dense text, two characters a token
        ([PICTURE] * 10, 47_840),  # the most Claude charges for ten
        ([{"type": "file", "file": {"file_id": "x"}}], 20_000),
    ],
)
def test_the_high_estimate_is_never_too_low(content: Any, real: int) -> None:
    messages = [{"role": "user", "content": content}]
    assert real <= at_most(messages, {}) <= real * 4


def test_the_high_estimate_counts_everything_that_is_sent() -> None:
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [{"x": "y" * 4000}]},
        {"role": "user", "content": "hi"},
    ]
    tools = [{"function": {"description": "z" * 4000}}]
    assert at_most(messages, {"tools": tools}) >= 4000
    assert at_most(messages, {"tools": tools}) > count(messages, {"tools": tools})
