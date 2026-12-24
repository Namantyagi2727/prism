import time
from dataclasses import dataclass

FAILURE_THRESHOLD = 3
OPEN_DURATION_S = 30


@dataclass
class _State:
    failures: int = 0
    opened_at: float | None = None
    # When the half-open test request started, if one is running.
    testing_since: float | None = None


class CircuitBreaker:
    """Stops calling a provider that keeps failing.

    closed     every request goes through
    open       after `failure_threshold` failures in a row, none do
    half-open  after `open_duration_s`, one test request goes through. If it
               works the circuit closes; if it fails the wait starts again. If
               it's still out after another `open_duration_s`, the next may try.
    """

    def __init__(
        self,
        failure_threshold: int = FAILURE_THRESHOLD,
        open_duration_s: float = OPEN_DURATION_S,
    ) -> None:
        self._threshold = failure_threshold
        self._duration = open_duration_s
        self._states: dict[str, _State] = {}

    def _state(self, provider: str) -> _State:
        return self._states.setdefault(provider, _State())

    def is_open(self, provider: str) -> bool:
        opened_at = self._state(provider).opened_at
        return opened_at is not None and time.monotonic() - opened_at < self._duration

    def allow(self, provider: str) -> bool:
        """Whether to send this request. In half-open, claims the test slot.

        The caller reports back with record_start, record_success or
        record_failure. If it has the test slot and learned nothing, release.
        """
        s = self._state(provider)
        if s.opened_at is None:
            return True
        now = time.monotonic()
        if self.is_open(provider) or (
            s.testing_since is not None and now - s.testing_since < self._duration
        ):
            return False
        s.testing_since = now
        return True

    def is_testing(self, provider: str) -> bool:
        """Right after `allow`, whether the request it let through is the test."""
        return self._state(provider).testing_since is not None

    def release(self, provider: str) -> None:
        """Give the test slot back without a result, e.g. the caller hung up."""
        self._state(provider).testing_since = None

    def record_failure(self, provider: str) -> None:
        s = self._state(provider)
        s.failures += 1
        s.testing_since = None
        if s.failures >= self._threshold:
            s.opened_at = time.monotonic()

    def record_start(self, provider: str) -> None:
        """A stream began, so stop holding others back. But one more failure
        opens the circuit again, until a whole reply has come through."""
        s = self._state(provider)
        if s.opened_at is not None:
            self._states[provider] = _State(failures=self._threshold - 1)

    def record_success(self, provider: str) -> None:
        self._states[provider] = _State()

    def reset(self) -> None:
        """Forget everything, as if freshly started."""
        self._states.clear()


circuit_breaker = CircuitBreaker()
