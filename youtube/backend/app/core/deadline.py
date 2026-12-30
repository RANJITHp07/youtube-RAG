"""A time limit shared by the slow steps of one request."""

import queue
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

from app.core.exceptions import DeadlineError


class Deadline:
    def __init__(self, seconds: float) -> None:
        self._end = time.monotonic() + seconds

    def remaining(self) -> float:
        return max(self._end - time.monotonic(), 0.0)

    def run[T](self, call: Callable[[], T]) -> T:
        """Return the result of a blocking call, or give up when time runs out."""
        return next(self.iterate(call() for _ in range(1)))

    def iterate[T](self, items: Iterator[T]) -> Iterator[T]:
        """Yield from a blocking iterator, or give up when time runs out.

        A blocked thread cannot be stopped, so the items are read in another one.
        That thread is abandoned on timeout and ends when its current call returns.
        """
        if not self.remaining():
            raise DeadlineError("No time left for this request")
        results: queue.Queue[tuple[str, Any]] = queue.Queue()
        abandoned = threading.Event()

        def read() -> None:
            try:
                for item in items:
                    results.put(("item", item))
                    if abandoned.is_set():
                        return
                results.put(("end", None))
            except BaseException as exc:
                results.put(("error", exc))

        threading.Thread(target=read, daemon=True).start()
        try:
            while True:
                try:
                    kind, value = results.get(timeout=self.remaining())
                except queue.Empty:
                    raise DeadlineError("The request took too long") from None
                if kind == "end":
                    return
                if kind == "error":
                    raise value
                yield value
        finally:
            abandoned.set()
