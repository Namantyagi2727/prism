import uuid

from prism.core.auth import rate_limit_key


def test_each_key_and_minute_is_counted_separately() -> None:
    a, b = uuid.uuid4(), uuid.uuid4()
    assert len({rate_limit_key(a, 1), rate_limit_key(a, 2), rate_limit_key(b, 1)}) == 3
