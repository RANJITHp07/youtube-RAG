from pathlib import Path

from app.database.chat_history import ChatHistory


def test_limit_returns_newest_turns_oldest_first(tmp_path: Path) -> None:
    history = ChatHistory(str(tmp_path / "history.sqlite3"), retention_days=1)
    for question in ("one", "two", "three"):
        history.add("session", "video", question, "answer", [])

    def questions(limit: int | None = None) -> list[str]:
        return [turn["question"] for turn in history.list("session", "video", limit)]

    assert questions() == ["one", "two", "three"]
    assert questions(2) == ["two", "three"]
    assert questions(10) == ["one", "two", "three"]
