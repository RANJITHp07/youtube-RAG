import pytest

from app.core.exceptions import RateLimitError
from app.core.rate_limit import Limit, RateLimiter


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def test_blocks_until_the_window_passes() -> None:
    clock = Clock()
    limiter = RateLimiter(clock)
    limit = [Limit("a", 2, 60)]
    limiter.check(limit)
    limiter.check(limit)

    with pytest.raises(RateLimitError) as error:
        limiter.check(limit)
    assert error.value.retry_after == 60

    clock.now = 60
    limiter.check(limit)


def test_a_refused_request_uses_no_allowance() -> None:
    limiter = RateLimiter(Clock())
    both = [Limit("mine", 1, 60), Limit("all", 2, 60)]
    limiter.check(both)
    with pytest.raises(RateLimitError):
        limiter.check(both)

    limiter.check([Limit("all", 2, 60)])
