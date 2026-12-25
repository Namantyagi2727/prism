import time

from prism.core.circuit_breaker import CircuitBreaker


def test_initially_closed() -> None:
    cb = CircuitBreaker()
    assert cb.is_open("ollama") is False


def test_opens_after_threshold_failures() -> None:
    cb = CircuitBreaker()
    cb.record_failure("ollama")
    cb.record_failure("ollama")
    assert cb.is_open("ollama") is False  # not yet
    cb.record_failure("ollama")
    assert cb.is_open("ollama") is True  # 3rd failure opens it


def test_success_resets_failures() -> None:
    cb = CircuitBreaker()
    cb.record_failure("ollama")
    cb.record_failure("ollama")
    cb.record_success("ollama")
    cb.record_failure("ollama")
    cb.record_failure("ollama")
    assert cb.is_open("ollama") is False  # reset means we need 3 fresh failures


def test_half_open_after_cooldown() -> None:
    cb = CircuitBreaker(open_duration_s=0.05)
    cb.record_failure("ollama")
    cb.record_failure("ollama")
    cb.record_failure("ollama")
    assert cb.is_open("ollama") is True  # open within the 50ms window
    time.sleep(0.1)
    assert cb.is_open("ollama") is False  # cooldown expired → half-open


def test_independent_providers() -> None:
    cb = CircuitBreaker()
    cb.record_failure("ollama")
    cb.record_failure("ollama")
    cb.record_failure("ollama")
    assert cb.is_open("ollama") is True
    assert cb.is_open("openai") is False


def _tripped(open_duration_s: float) -> CircuitBreaker:
    cb = CircuitBreaker(open_duration_s=open_duration_s)
    for _ in range(3):
        cb.record_failure("ollama")
    return cb


def test_open_circuit_refuses_requests() -> None:
    assert _tripped(30).allow("ollama") is False


def test_half_open_lets_exactly_one_request_through() -> None:
    cb = _tripped(0.05)
    time.sleep(0.06)
    assert [cb.allow("ollama") for _ in range(5)] == [True] + [False] * 4


def test_failed_test_request_reopens_at_once() -> None:
    cb = _tripped(0.05)
    time.sleep(0.06)
    assert cb.allow("ollama") is True
    cb.record_failure("ollama")  # one failure is enough, not three
    assert cb.is_open("ollama") is True
    assert cb.allow("ollama") is False


def test_successful_test_request_closes_the_circuit() -> None:
    cb = _tripped(0.05)
    time.sleep(0.06)
    assert cb.allow("ollama") is True
    cb.record_success("ollama")
    assert [cb.allow("ollama") for _ in range(3)] == [True] * 3


def test_abandoned_test_request_frees_its_slot() -> None:
    cb = _tripped(0.05)
    time.sleep(0.06)
    assert cb.allow("ollama") is True
    cb.release("ollama")  # the caller hung up before we learned anything
    assert cb.allow("ollama") is True


def test_a_slow_test_request_does_not_hold_the_slot_forever() -> None:
    cb = _tripped(0.05)
    time.sleep(0.06)
    assert cb.allow("ollama") is True
    assert cb.allow("ollama") is False
    time.sleep(0.06)
    assert cb.allow("ollama") is True  # the first is still out, so try another


def test_answering_closes_the_circuit_but_one_more_failure_opens_it() -> None:
    cb = _tripped(0.05)
    time.sleep(0.06)
    assert cb.allow("ollama") is True
    cb.record_start("ollama")
    assert cb.allow("ollama") is True
    cb.record_failure("ollama")
    assert cb.is_open("ollama") is True


def test_starting_to_answer_does_not_forget_earlier_failures() -> None:
    cb = CircuitBreaker()
    for _ in range(3):
        cb.record_start("ollama")
        cb.record_failure("ollama")
    assert cb.is_open("ollama") is True
