"""Runs against a real local Chroma database in a temporary directory."""

from pathlib import Path

import chromadb
import pytest
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document

from app.core.exceptions import VectorStoreError
from app.core.settings import Settings
from app.database.vector_store import VectorStore


def _settings(path: Path, model: str = "model-a") -> Settings:
    return Settings(
        chroma_path=str(path),
        keyword_index_path=str(path / "keywords.sqlite3"),
        chroma_host=None,
        chroma_collection="transcripts",
        embedding_model=model,
    )


def _docs(video_id: str, *texts: str) -> list[Document]:
    return [
        Document(
            page_content=text,
            metadata={
                "video_id": video_id,
                "chunk_index": index,
                "start_seconds": index,
                "source": "s",
            },
        )
        for index, text in enumerate(texts)
    ]


def _stored(path: Path) -> dict[str, str]:
    """Read back ``{id: text}`` straight from Chroma."""
    client = chromadb.PersistentClient(
        path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
    )
    rows = client.get_collection("transcripts", embedding_function=None).get()
    return dict(zip(rows["ids"], rows["documents"] or [], strict=True))


@pytest.fixture
def store(tmp_path: Path) -> VectorStore:
    return VectorStore.from_settings(_settings(tmp_path))


def test_saves_chunks_under_stable_ids(store: VectorStore, tmp_path: Path) -> None:
    store.replace_video("a", _docs("a", "one", "two"), [[1.0, 0.0], [0.0, 1.0]])

    assert _stored(tmp_path) == {"a:0": "one", "a:1": "two"}


def test_reingesting_replaces_chunks_and_keeps_other_videos(
    store: VectorStore, tmp_path: Path
) -> None:
    store.replace_video("a", _docs("a", "one", "two", "three"), [[1.0, 0.0]] * 3)
    store.replace_video("b", _docs("b", "other"), [[1.0, 0.0]])

    store.replace_video("a", _docs("a", "new"), [[1.0, 0.0]])

    assert _stored(tmp_path) == {"a:0": "new", "b:0": "other"}


def test_refuses_collection_built_with_another_model(tmp_path: Path) -> None:
    VectorStore.from_settings(_settings(tmp_path, "model-a"))

    with pytest.raises(VectorStoreError, match="model-a"):
        VectorStore.from_settings(_settings(tmp_path, "model-b"))


def test_wrong_vector_size_becomes_application_error(store: VectorStore) -> None:
    store.replace_video("a", _docs("a", "two dims"), [[1.0, 0.0]])

    with pytest.raises(VectorStoreError):
        store.replace_video("b", _docs("b", "three dims"), [[1.0, 0.0, 0.0]])


def test_rejects_mismatched_input(store: VectorStore) -> None:
    with pytest.raises(ValueError, match="one embedding per document"):
        store.replace_video("a", _docs("a", "x"), [])


def test_finds_a_word_that_meaning_ranks_last(store: VectorStore) -> None:
    store.replace_video("a", _docs("a", "talk", "zyntra talk zyntra", "zyntra"), [[1.0, 0.0]] * 3)

    found = store.keyword_search("a", "Zyntra?", [1.0, 0.0], 10)

    assert sorted(passage["text"] for passage in found) == ["zyntra", "zyntra talk zyntra"]
    assert found[0]["score"] == 1.0


def test_indexes_videos_stored_without_keywords(store: VectorStore, tmp_path: Path) -> None:
    store.replace_video("a", _docs("a", "one", "zyntra"), [[1.0, 0.0]] * 2)
    (tmp_path / "keywords.sqlite3").unlink()
    reopened = VectorStore.from_settings(_settings(tmp_path))

    found = reopened.keyword_search("a", "zyntra", [1.0, 0.0], 10)

    assert [passage["text"] for passage in found] == ["zyntra"]


def test_knows_which_videos_are_saved(store: VectorStore) -> None:
    store.replace_video("a", _docs("a", "one"), [[1.0, 0.0]])

    assert store.has_video("a")
    assert not store.has_video("b")
