"""Sliding-window rate limiting, held in memory by a single process."""

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from app.core.exceptions import RateLimitError

_SWEEP_EVERY_SECONDS = 600


@dataclass(frozen=True, slots=True)
class Limit:
    """At most ``requests`` for one ``key`` within any ``seconds``."""

    key: str
    requests: int
    seconds: int


class RateLimiter:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        # Per (key, window): the times of accepted requests, oldest first.
        self._hits: dict[tuple[str, int], deque[float]] = {}
        self._next_sweep = clock() + _SWEEP_EVERY_SECONDS

    def check(self, limits: Sequence[Limit]) -> None:
        """Count one request against every limit, or raise and count none."""
        with self._lock:
            now = self._clock()
            self._sweep(now)
            windows = []
            wait = 0.0
            for limit in limits:
                hits = self._hits.setdefault((limit.key, limit.seconds), deque())
                while hits and hits[0] <= now - limit.seconds:
                    hits.popleft()
                if len(hits) >= limit.requests:
                    wait = max(wait, hits[0] + limit.seconds - now)
                windows.append(hits)
            if wait > 0:
                raise RateLimitError(retry_after=math.ceil(wait))
            for hits in windows:
                hits.append(now)

    def _sweep(self, now: float) -> None:
        """Forget idle keys so memory does not grow with every new address."""
        if now < self._next_sweep:
            return
        self._next_sweep = now + _SWEEP_EVERY_SECONDS
        for key, hits in list(self._hits.items()):
            if not hits or hits[-1] <= now - key[1]:
                del self._hits[key]
