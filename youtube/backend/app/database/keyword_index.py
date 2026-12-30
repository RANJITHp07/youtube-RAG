"""SQLite FTS5 index of the words in each chunk, for keyword search."""

import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path

from app.core.exceptions import VectorStoreError

# Indian scripts write vowels as marks, which \w leaves out. These are their Unicode blocks,
# without the danda punctuation, plus the joiners used inside Malayalam words.
_LETTER = r"[\w\u0900-\u0963\u0966-\u0D7F\u200C\u200D]"
# Keeps codes and versions such as ERR_404, 0x80070005, gpt-4 and 3.12 whole.
_WORD = re.compile(rf"{_LETTER}+(?:[.-]{_LETTER}+)*")
# Question words that would otherwise make almost every chunk a keyword match.
_STOPWORDS = frozenset(
    """
    a about an and are as at be been but by can could did do does for from had has have he
    her his how i if in is it its me my of on or our s say said she should so t tell than
    that the their them then there these they this those to us video was we were what when
    where which who why will with would you your
    """.split()  # noqa: SIM905
)

_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_words USING fts5(
    video_id UNINDEXED, chunk_index UNINDEXED, words, tokenize = 'ascii'
);
CREATE TABLE IF NOT EXISTS indexed_videos (video_id TEXT PRIMARY KEY);
"""


def _tokens(text: str) -> list[str]:
    """Split text into words, each hex encoded so FTS5 cannot split it any further."""
    return [word.encode().hex() for word in _WORD.findall(text.lower()) if word not in _STOPWORDS]


class KeywordIndex:
    """Opens a connection per call, so it is safe to use from several threads."""

    def __init__(self, path: str) -> None:
        self._path = Path(path)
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
            raise VectorStoreError(f"Keyword index failed: {exc}") from exc

    def contains(self, video_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM indexed_videos WHERE video_id = ?", (video_id,)
            ).fetchone()
        return row is not None

    def replace_video(self, video_id: str, chunks: Sequence[tuple[int, str]]) -> None:
        """Index the ``(chunk_index, text)`` pairs of one video, replacing any earlier."""
        with self._connect() as connection:
            connection.execute("DELETE FROM chunk_words WHERE video_id = ?", (video_id,))
            connection.executemany(
                "INSERT INTO chunk_words (video_id, chunk_index, words) VALUES (?, ?, ?)",
                [(video_id, index, " ".join(_tokens(text))) for index, text in chunks],
            )
            connection.execute("INSERT OR IGNORE INTO indexed_videos VALUES (?)", (video_id,))

    def remove_video(self, video_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM chunk_words WHERE video_id = ?", (video_id,))
            connection.execute("DELETE FROM indexed_videos WHERE video_id = ?", (video_id,))

    def search(self, video_id: str, query: str, limit: int) -> list[int]:
        """Return the indexes of chunks sharing a word with the query, best first (BM25)."""
        terms = sorted(set(_tokens(query)))
        if not terms:
            return []
        match = " OR ".join(f'"{term}"' for term in terms)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT chunk_index FROM chunk_words "
                "WHERE chunk_words MATCH ? AND video_id = ? "
                "ORDER BY rank, chunk_index LIMIT ?",
                (match, video_id, limit),
            ).fetchall()
        return [int(index) for (index,) in rows]
