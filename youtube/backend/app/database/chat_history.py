"""SQLite-backed chat history, kept per session and video."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from app.core.exceptions import HistoryError

# Older turns are dropped, so one client cannot grow the file without limit.
MAX_TURNS = 50

_SCHEMA = """
CREATE TABLE IF NOT EXISTS session_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    results TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS session_turns_by_chat ON session_turns (session_id, video_id, id);
CREATE INDEX IF NOT EXISTS session_turns_by_age ON session_turns (created_at);
CREATE TABLE IF NOT EXISTS video_summaries (
    video_id TEXT PRIMARY KEY,
    source_hash TEXT NOT NULL,
    summary TEXT NOT NULL
);
"""

_SAME_CHAT = "session_id = ? AND video_id = ?"


class ChatHistory:
    """Opens a connection per call, so it is safe to use from several threads."""

    def __init__(self, path: str, retention_days: int) -> None:
        self._path = Path(path)
        self._retention = f"-{retention_days} days"
        with self._connect() as connection:
            connection.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # The inner block commits, or rolls back on error.
            with closing(sqlite3.connect(self._path)) as connection, connection:
                yield connection
        except (sqlite3.Error, OSError) as exc:
            raise HistoryError(f"Chat history failed: {exc}") from exc

    def add(
        self,
        session_id: str,
        video_id: str,
        question: str,
        answer: str,
        results: list[dict[str, Any]],
    ) -> None:
        chat = (session_id, video_id)
        with self._connect() as connection:
            # Expired sessions can never be read again.
            connection.execute(
                "DELETE FROM session_turns "
                "WHERE created_at < strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?)",
                (self._retention,),
            )
            connection.execute(
                "INSERT INTO session_turns (session_id, video_id, question, answer, results) "
                "VALUES (?, ?, ?, ?, ?)",
                (*chat, question, answer, json.dumps(results)),
            )
            connection.execute(
                f"DELETE FROM session_turns WHERE {_SAME_CHAT} AND id NOT IN "
                f"(SELECT id FROM session_turns WHERE {_SAME_CHAT} ORDER BY id DESC LIMIT ?)",
                (*chat, *chat, MAX_TURNS),
            )

    def list(
        self, session_id: str, video_id: str, limit: int | None = None
    ) -> list[dict[str, Any]]:
        """Return the turns of one chat, oldest first, or only the newest `limit`."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT question, answer, results, created_at FROM session_turns "
                f"WHERE {_SAME_CHAT} ORDER BY id DESC LIMIT ?",
                # SQLite reads a negative limit as no limit.
                (session_id, video_id, -1 if limit is None else limit),
            ).fetchall()
        return [
            {
                "question": question,
                "answer": answer,
                "results": json.loads(results),
                "created_at": created_at,
            }
            for question, answer, results, created_at in reversed(rows)
        ]

    def get_summary(self, video_id: str, source_hash: str) -> str | None:
        """Return the saved summary of a video, unless its transcript has changed since."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT summary FROM video_summaries WHERE video_id = ? AND source_hash = ?",
                (video_id, source_hash),
            ).fetchone()
        return str(row[0]) if row else None

    def save_summary(self, video_id: str, source_hash: str, summary: str) -> None:
        """Store the summary of a video. It is shared by every session."""
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO video_summaries (video_id, source_hash, summary) "
                "VALUES (?, ?, ?)",
                (video_id, source_hash, summary),
            )

    def clear(self, session_id: str, video_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                f"DELETE FROM session_turns WHERE {_SAME_CHAT}", (session_id, video_id)
            )
