from unittest.mock import Mock

import pytest

from app.core.exceptions import EmbeddingError
from app.services.embedding import EmbeddingModel


def test_model_loads_lazily_and_only_once() -> None:
    model = Mock()
    model.encode.return_value.tolist.return_value = [[1.0, 0.0]]
    loader = Mock(return_value=model)
    embedder = EmbeddingModel("name", 8, loader=loader)
    loader.assert_not_called()

    embedder.embed_documents(["a"])
    assert embedder.embed_documents(["b"]) == [[1.0, 0.0]]

    loader.assert_called_once_with("name")


def test_empty_input_does_not_load_model() -> None:
    loader = Mock()

    assert EmbeddingModel("name", 8, loader=loader).embed_documents([]) == []
    loader.assert_not_called()


def test_load_failure_becomes_application_error() -> None:
    embedder = EmbeddingModel("name", 8, loader=Mock(side_effect=OSError))

    with pytest.raises(EmbeddingError):
        embedder.embed_documents(["a"])
