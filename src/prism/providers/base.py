"""What every provider has to offer the gateway.

Requests, replies and stream chunks all use the OpenAI chat format. A provider
with a different API translates in both directions.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any

Message = dict[str, Any]
Chunk = dict[str, Any]


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int  # the whole prompt, cached part included
    completion_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass(frozen=True)
class ChatResult:
    raw: dict[str, Any]
    usage: Usage | None  # None when the provider didn't say


class UnsupportedFeature(Exception):
    """The provider can't do something the request asks for."""

    def __init__(self, provider: str, field: str, why: str = "") -> None:
        self.field = field
        self.provider = provider
        super().__init__(f"doesn't support '{field}'{why and f' ({why})'}")


class ProviderError(Exception):
    """A call failed. The text is safe to show to the app.

    rejected  the request itself was refused, so the app needs to change it
    down      the provider isn't usable right now, which the circuit breaker counts
    abandoned Prism stopped waiting, but the provider may still charge for it
    """

    def __init__(
        self,
        message: str,
        *,
        rejected: bool = False,
        down: bool = False,
        abandoned: bool = False,
    ) -> None:
        self.rejected = rejected
        self.down = down
        self.abandoned = abandoned
        super().__init__(message)


def error_for_status(status: int, details: str = "") -> ProviderError:
    """Only a refused request passes on the provider's own words. Others could
    repeat a key or an internal address."""
    if status in (400, 413, 415, 422):
        return ProviderError(
            f"refused the request: {details or f'HTTP {status}'}", rejected=True
        )
    if status in (401, 403):
        return ProviderError("rejected the API key Prism uses", down=True)
    if status == 402:
        return ProviderError("has a billing problem", down=True)
    if status == 404:
        return ProviderError("doesn't have this model")
    if status == 429:
        # Not `down`: the limit is often for one model, or set off by one app.
        return ProviderError("is limiting how fast Prism can call it")
    if status in (408, 504):
        return ProviderError("took too long to answer", down=True)
    if status == 529:
        return ProviderError("is overloaded", down=True)
    return ProviderError(f"had an error (HTTP {status})", down=True)


# Values that ask for what happens anyway, so leaving them out changes nothing.
NO_EFFECT: Mapping[str, Any] = {
    "n": 1,
    "logprobs": False,
    "logit_bias": {},
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "top_p": 1,
    "tool_choice": "auto",
    "parallel_tool_calls": True,
    "service_tier": "auto",
    "store": False,
}
# Labels for the provider's own records. They never change the reply.
LABELS = ("user", "safety_identifier", "metadata", "prompt_cache_key")


def sort_params(
    provider: str,
    params: Mapping[str, Any],
    supported: frozenset[str],
    no_effect: Mapping[str, Any] = NO_EFFECT,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Split params into what to send and which labels were left out.

    Raises UnsupportedFeature for anything that would be lost.
    """
    send: dict[str, Any] = {}
    ignored: list[str] = []
    for field, value in params.items():
        if field in supported:
            send[field] = value
        elif field in LABELS:
            ignored.append(field)
        elif not (field in no_effect and value == no_effect[field]):
            raise UnsupportedFeature(provider, field)
    return send, tuple(ignored)


class BaseProvider(ABC):
    name: str = ""

    @property
    def configured(self) -> bool:
        """False when it's missing a key and shouldn't be tried."""
        return True

    def check(
        self, messages: list[Message], model: str, params: Mapping[str, Any]
    ) -> tuple[str, ...]:
        """Raise UnsupportedFeature if the request can't be honoured in full.

        Returns the labels that will be left out.
        """
        return ()

    # The "/" lets a request have a field called "self" or "model".
    @abstractmethod
    async def chat(
        self, messages: list[Message], model: str, /, **params: Any
    ) -> ChatResult: ...

    @abstractmethod
    def stream(
        self, messages: list[Message], model: str, /, **params: Any
    ) -> AsyncIterator[Chunk]:
        """Yield chunks, ending with one that has no choices and the usage.

        A chunk without choices can also carry "thinking_tokens": roughly how
        many the model has thought since the last one. Apps never see those.
        """

    async def close(self) -> None:
        """Release connections. Called once, at shutdown."""
