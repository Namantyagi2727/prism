from datetime import date
from decimal import Decimal

import pytest

from prism.core.cost import calculate_cost, price_sources, provider_for_model

MILLION = 1_000_000


def test_ollama_is_free() -> None:
    cost = calculate_cost(
        "ollama", "llama3.2:3b", prompt_tokens=100, completion_tokens=50
    )
    assert cost == Decimal("0")


def test_openai_gpt4o_mini_cost() -> None:
    # $0.15 per million input, $0.60 per million output
    cost = calculate_cost(
        "openai", "gpt-4o-mini", prompt_tokens=1_000_000, completion_tokens=1_000_000
    )
    assert cost == Decimal("0.75")  # 0.15 + 0.60


def test_haiku_4_5_costs_one_dollar_in_and_five_out() -> None:
    cost = calculate_cost("anthropic", "claude-haiku-4-5-20251001", MILLION, MILLION)
    assert cost == Decimal("6")


@pytest.mark.parametrize(
    ("provider", "model"),
    [("unknown", "mystery-model"), ("anthropic", "claude-imaginary-9")],
)
def test_unknown_price_is_none_not_zero(provider: str, model: str) -> None:
    assert calculate_cost(provider, model, 500, 200) is None


def test_cost_scales_with_tokens() -> None:
    cost_small = calculate_cost(
        "openai", "gpt-4o-mini", prompt_tokens=100, completion_tokens=50
    )
    cost_large = calculate_cost(
        "openai", "gpt-4o-mini", prompt_tokens=1000, completion_tokens=500
    )
    assert cost_small is not None and cost_large is not None
    assert cost_large > cost_small
    assert cost_large == cost_small * 10


def test_cached_tokens_are_charged_at_their_own_rates() -> None:
    # prompt_tokens is the whole prompt. Of 200k, 150k was read from the cache
    # at $0.20, 40k was written to it at $5 and 10k was plain input at $4.
    cost = calculate_cost(
        "anthropic",
        "claude-opus-5-6",
        prompt_tokens=200_000,
        completion_tokens=0,
        cache_read_tokens=150_000,
        cache_write_tokens=40_000,
    )
    assert cost == Decimal("0.03") + Decimal("0.20") + Decimal("0.04")


def test_cached_tokens_without_a_cached_rate_cost_full_price() -> None:
    with_cache = calculate_cost(
        "openai", "gpt-4o-mini", 1000, 0, cache_write_tokens=1000
    )
    assert with_cache == calculate_cost("openai", "gpt-4o-mini", 1000, 0)


def test_haiku_5_5_long_prompt_tier_starts_above_100k() -> None:
    at_limit = calculate_cost("anthropic", "claude-haiku-5-5", 100_000, 1000)
    over = calculate_cost("anthropic", "claude-haiku-5-5", 100_001, 1000)
    assert at_limit == Decimal("0.0105")  # 100k at $0.10 + 1k at $0.50
    assert over == Decimal("0.0525005")  # 100,001 at $0.50 + 1k at $2.50


def test_haiku_5_5_long_prompt_tier_counts_cached_tokens() -> None:
    cost = calculate_cost(
        "anthropic", "claude-haiku-5-5", 120_000, 0, cache_read_tokens=120_000
    )
    assert cost == Decimal("0.006")  # 120k at the long-prompt rate of $0.05


def test_every_price_names_its_source_and_date() -> None:
    sources = price_sources()
    assert sources["anthropic"].source.startswith("https://platform.claude.com/")
    assert sources["openai"].source.startswith("https://developers.openai.com/")
    assert all(isinstance(s.checked, date) for s in sources.values())


def test_provider_for_model_finds_a_priced_model() -> None:
    assert provider_for_model("claude-opus-5-6") == "anthropic"
    assert provider_for_model("gpt-4o-mini") == "openai"
    assert provider_for_model("mystery-model") is None
