from pathlib import Path

import pytest

from app.database.keyword_index import KeywordIndex


@pytest.fixture
def index(tmp_path: Path) -> KeywordIndex:
    return KeywordIndex(str(tmp_path / "keywords.sqlite3"))


def _save(index: KeywordIndex, video_id: str, *texts: str) -> None:
    index.replace_video(video_id, list(enumerate(texts)))


def test_keeps_codes_whole(index: KeywordIndex) -> None:
    _save(index, "a", "error 404 page", "it failed with ERR_404.", "code 0x80070005 appears")

    assert index.search("a", "what is err_404?", 10) == [1]
    assert index.search("a", "0x80070005", 10) == [2]


def test_keeps_indian_language_words_whole(index: KeywordIndex) -> None:
    _save(index, "a", "ഇത് മലയാളം വീഡിയോ ആണ്", "മലയ പർവ്വതം", "यह हिन्दी है")

    assert index.search("a", "മലയാളം", 10) == [0]
    assert index.search("a", "हिन्दी।", 10) == [2]


def test_ignores_question_words(index: KeywordIndex) -> None:
    _save(index, "a", "what it is", "about the video")

    assert index.search("a", "what is it about?", 10) == []


def test_searches_and_replaces_one_video_at_a_time(index: KeywordIndex) -> None:
    _save(index, "a", "zyntra", "other")
    _save(index, "b", "zyntra")

    _save(index, "a", "new", "zyntra")

    assert index.search("a", "zyntra", 10) == [1]
    assert index.search("b", "zyntra", 10) == [0]
