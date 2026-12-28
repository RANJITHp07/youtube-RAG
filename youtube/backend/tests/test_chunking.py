import pytest

from app.services.chunking import chunk_transcript
from app.services.transcript import Snippet

SNIPPETS = [Snippet(text=f"word{i}", start=i * 10.5) for i in range(10)]


def test_chunks_respect_size_and_cover_everything() -> None:
    docs = chunk_transcript("vid", SNIPPETS, chunk_size=20, chunk_overlap=6)

    assert all(len(doc.page_content) <= 20 for doc in docs)
    words = {word for doc in docs for word in doc.page_content.split()}
    assert words == {snippet.text for snippet in SNIPPETS}


def test_neighbouring_chunks_overlap_and_keep_timestamps() -> None:
    first, second = chunk_transcript("vid", SNIPPETS, chunk_size=20, chunk_overlap=6)[:2]

    assert first.page_content.split()[-1] == second.page_content.split()[0]
    assert second.metadata["start_seconds"] == 21
    assert second.metadata["source"].endswith("v=vid&t=21s")


def test_oversized_snippet_is_split_and_keeps_its_timestamp() -> None:
    docs = chunk_transcript("vid", [Snippet("x" * 25, 7), Snippet("y", 9)], 10, 0)

    assert all(len(doc.page_content) <= 10 for doc in docs)
    assert [doc.metadata["start_seconds"] for doc in docs] == [7, 7, 7, 9]


def test_repeated_text_still_gets_advancing_timestamps() -> None:
    snippets = [Snippet("same words here.", i * 10) for i in range(6)]

    docs = chunk_transcript("vid", snippets, chunk_size=34, chunk_overlap=17)

    starts = [doc.metadata["start_seconds"] for doc in docs]
    assert starts == sorted(set(starts))
    assert all(doc.page_content.endswith(".") for doc in docs)


def test_empty_input_gives_no_chunks() -> None:
    assert chunk_transcript("vid", [], 10, 0) == []


def test_rejects_overlap_not_smaller_than_size() -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_transcript("vid", SNIPPETS, 10, 10)
