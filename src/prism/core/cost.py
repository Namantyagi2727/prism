"""What a request cost, from the prices in prices.toml."""

import tomllib
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

_PER_MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class Rates:
    input: Decimal
    output: Decimal
    cache_read: Decimal
    cache_write: Decimal


@dataclass(frozen=True)
class ModelPrice:
    rates: Rates
    # Some models charge more for the whole request once the prompt is long.
    long_above: int | None = None
    long_rates: Rates | None = None

    def for_prompt(self, prompt_tokens: int) -> Rates:
        if self.long_rates and self.long_above and prompt_tokens > self.long_above:
            return self.long_rates
        return self.rates


@dataclass(frozen=True)
class PriceSource:
    source: str
    checked: date
    cache_minutes: int | None = None


def _rates(row: dict[str, Decimal]) -> Rates:
    # Without a separate cached rate, cached tokens cost the same as any other.
    return Rates(
        input=row["input"],
        output=row["output"],
        cache_read=row.get("cache_read", row["input"]),
        cache_write=row.get("cache_write", row["input"]),
    )


def _load() -> tuple[
    dict[tuple[str, str], ModelPrice], frozenset[str], dict[str, PriceSource]
]:
    text = (Path(__file__).parent / "prices.toml").read_text()
    prices: dict[tuple[str, str], ModelPrice] = {}
    free: set[str] = set()
    sources: dict[str, PriceSource] = {}
    for provider, section in tomllib.loads(text, parse_float=Decimal).items():
        sources[provider] = PriceSource(
            section["source"], section["checked"], section.get("cache_minutes")
        )
        if section.get("free"):
            free.add(provider)
        for model, row in section.get("models", {}).items():
            long_row = row.get("long_prompt")
            prices[(provider, model)] = ModelPrice(
                rates=_rates(row),
                long_above=long_row["above"] if long_row else None,
                long_rates=_rates(long_row) if long_row else None,
            )
    return prices, frozenset(free), sources


_PRICES, _FREE_PROVIDERS, _SOURCES = _load()


def price_sources() -> dict[str, PriceSource]:
    return dict(_SOURCES)


def cache_lifetime_s(provider: str) -> int | None:
    """How long the provider's cache outlives its last use, if it has one."""
    source = _SOURCES.get(provider)
    minutes = source.cache_minutes if source else None
    return None if minutes is None else minutes * 60


def provider_for_model(model: str) -> str | None:
    """The provider that sells this exact model, if it's in the price list."""
    return next((p for p, m in _PRICES if m == model), None)


def is_free(provider: str) -> bool:
    return provider in _FREE_PROVIDERS


def calculate_cost(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> Decimal | None:
    """Cost in US dollars, or None when the price isn't known.

    prompt_tokens is the whole prompt, including the cached part.
    """
    if provider in _FREE_PROVIDERS:
        return Decimal("0")
    price = _PRICES.get((provider, model))
    if price is None:
        return None
    rates = price.for_prompt(prompt_tokens)
    uncached = max(prompt_tokens - cache_read_tokens - cache_write_tokens, 0)
    return (
        rates.input * uncached
        + rates.cache_read * cache_read_tokens
        + rates.cache_write * cache_write_tokens
        + rates.output * completion_tokens
    ) / _PER_MILLION
