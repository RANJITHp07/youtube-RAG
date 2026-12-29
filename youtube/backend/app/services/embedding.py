"""Sentence embedding with a lazily loaded model."""

import logging
import threading
from collections.abc import Callable, Sequence
from typing import Any

from langsmith import traceable

from app.core.exceptions import EmbeddingError

logger = logging.getLogger(__name__)


def _load_sentence_transformer(model_name: str) -> Any:
    # Imported here because it pulls in torch, which is slow to import.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class EmbeddingModel:
    """Thread-safe wrapper that loads the underlying model on first use."""

    def __init__(
        self,
        model_name: str,
        batch_size: int,
        loader: Callable[[str], Any] = _load_sentence_transformer,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._loader = loader
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def model(self) -> Any:
        with self._lock:
            if self._model is None:
                logger.info("Loading embedding model %s", self.model_name)
                try:
                    self._model = self._loader(self.model_name)
                except OSError as exc:
                    raise EmbeddingError(f"Could not load model {self.model_name!r}") from exc
        return self._model

    @traceable(
        name="embed_documents",
        run_type="embedding",
        process_inputs=lambda inputs: {"texts": len(inputs["texts"])},
        process_outputs=lambda vectors: {
            "vectors": len(vectors),
            "dimensions": len(vectors[0]) if vectors else 0,
        },
    )
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one unit-length vector per text."""
        if not texts:
            return []
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        result: list[list[float]] = vectors.tolist()
        return result
