from unittest.mock import Mock

import pytest

from app.core.settings import Settings
from app.services import ingestion
from app.services.transcript import Snippet


def test_each_chunk_gets_one_embedding_and_is_stored(monkeypatch: pytest.MonkeyPatch) -> None:
    snippets = [Snippet("hello", 0), Snippet("world", 5)]
    monkeypatch.setattr(ingestion, "fetch_transcript", Mock(return_value=snippets))
    embedder = Mock(embed_documents=Mock(return_value=[[1.0]]))

    store = Mock()

    result = ingestion.ingest_video("https://youtu.be/dQw4w9WgXcQ", Settings(), embedder, store)

    embedder.embed_documents.assert_called_once_with(["hello world"])
    assert len(result.documents) == len(result.embeddings) == 1
    store.replace_video.assert_called_once_with("dQw4w9WgXcQ", result.documents, result.embeddings)
