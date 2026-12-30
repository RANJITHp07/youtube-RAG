"""Notes on whole videos, written in the background and saved for reuse."""

import hashlib
import json
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from app.core.deadline import Deadline
from app.core.exceptions import DeadlineError
from app.database.chat_history import ChatHistory
from app.services.answering import Answerer

logger = logging.getLogger(__name__)

# Videos summarised at once. More would use up the model quota in bursts.
_WORKERS = 2


def _summarize(chunks: list[dict[str, Any]], answerer: Answerer, batch_size: int) -> str:
    """Summarise a long video in parts, then combine the notes, so nothing is skipped."""
    if len(chunks) <= batch_size:
        return answerer.summarize(chunks)
    notes = [
        {"text": answerer.summarize(chunks[start : start + batch_size])}
        for start in range(0, len(chunks), batch_size)
    ]
    return answerer.summarize(notes)


def _hash(chunks: list[dict[str, Any]]) -> str:
    # Adding the video again changes the chunks, which makes the old summary unused.
    return hashlib.sha256(json.dumps(chunks, sort_keys=True).encode()).hexdigest()


class Summaries:
    """Writes each summary once, however many callers ask for it."""

    def __init__(self, history: ChatHistory, answerer: Answerer, batch_size: int) -> None:
        self._history = history
        self._answerer = answerer
        self._batch_size = batch_size
        self._lock = threading.Lock()
        self._running: dict[tuple[str, str], Future[str]] = {}
        self._pool = ThreadPoolExecutor(max_workers=_WORKERS, thread_name_prefix="summary")

    def start(self, video_id: str, chunks: list[dict[str, Any]]) -> Future[str]:
        """Write the summary in the background, unless that is already happening."""
        key = (video_id, _hash(chunks))
        with self._lock:
            running = self._running.get(key)
            if running is not None:
                return running
            future = self._pool.submit(self._write, *key, chunks)
            self._running[key] = future
        # Outside the lock: a finished future runs its callback at once.
        future.add_done_callback(lambda done: self._finish(key, done))
        return future

    def get(self, video_id: str, chunks: list[dict[str, Any]], deadline: Deadline) -> str:
        """Return the summary, waiting for it no longer than the deadline.

        The work carries on after a timeout, so a later request finds it saved.
        """
        saved = self._history.get_summary(video_id, _hash(chunks))
        if saved is not None:
            return saved
        try:
            return self.start(video_id, chunks).result(timeout=deadline.remaining())
        except TimeoutError:
            raise DeadlineError(f"Summary of video {video_id} is not ready") from None

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _write(self, video_id: str, source_hash: str, chunks: list[dict[str, Any]]) -> str:
        summary = self._history.get_summary(video_id, source_hash)
        if summary is None:
            summary = _summarize(chunks, self._answerer, self._batch_size)
            self._history.save_summary(video_id, source_hash, summary)
        return summary

    def _finish(self, key: tuple[str, str], done: Future[str]) -> None:
        with self._lock:
            self._running.pop(key, None)
        if not done.cancelled() and (error := done.exception()):
            logger.error("Summarising video %s failed: %s", key[0], error)
