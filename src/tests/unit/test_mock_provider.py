import pytest

from prism.providers.mock_provider import MockProvider


@pytest.mark.parametrize("name", ["mock-openai", "mock-anthropic"])
async def test_mock_reply_is_unmistakably_a_mock(name: str) -> None:
    result = await MockProvider(name).chat([{"role": "user", "content": "hi"}], "m")
    assert str(result.raw["id"]).startswith("chatcmpl-mock")
    assert (
        result.raw["choices"][0]["message"]["content"]
        == f"[{name.replace('-', ' ')} response]"
    )
    assert result.usage is not None
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (10, 5)


async def test_mock_streams_the_same_reply() -> None:
    chunks = [
        c
        async for c in MockProvider("mock-openai").stream(
            [{"role": "user", "content": "hi"}], "m"
        )
    ]
    text = "".join(
        c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"]
    )
    assert text == "[mock openai response]"
    assert all(str(c["id"]).startswith("chatcmpl-mock") for c in chunks)
    assert chunks[-1]["usage"]["prompt_tokens"] == 10
