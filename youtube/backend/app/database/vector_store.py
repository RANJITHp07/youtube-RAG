"""Chroma-backed storage for transcript chunks."""

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Self

import chromadb
import httpx
from chromadb.api import ClientAPI
from chromadb.base_types import LiteralValue, LogicalOperator, Where, WhereOperator
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import ChromaError
from langchain_core.documents import Document
from langsmith import traceable

from app.core.exceptions import VectorStoreError
from app.core.settings import Settings

logger = logging.getLogger(__name__)

_MODEL_KEY = "embedding_model"


@contextmanager
def _storage_errors(action: str) -> Iterator[None]:
    try:
        yield
    except (ChromaError, httpx.HTTPError, OSError, ValueError) as exc:
        raise VectorStoreError(f"Vector store failed to {action}: {exc}") from exc


class VectorStore:
    """One Chroma collection holding vectors produced by a single embedding model."""

    def __init__(self, client: ClientAPI, collection_name: str, embedding_model: str) -> None:
        with _storage_errors("open the collection"):
            self._collection = client.get_or_create_collection(
                name=collection_name,
                metadata={_MODEL_KEY: embedding_model},
                configuration={"hnsw": {"space": "cosine"}},
                # Vectors are always supplied by the application.
                embedding_function=None,
            )
            self._max_batch_size = client.get_max_batch_size()

        # An existing collection keeps its original metadata. Mixing models would
        # make the stored vectors meaningless to compare.
        stored_model = (self._collection.metadata or {}).get(_MODEL_KEY)
        if stored_model != embedding_model:
            raise VectorStoreError(
                f"Collection {collection_name!r} was built with model {stored_model!r}, "
                f"not {embedding_model!r}. Use another collection or re-ingest into a new one."
            )

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Connect to a Chroma server if a host is set, otherwise use local files."""
        chroma_settings = ChromaSettings(anonymized_telemetry=False)
        with _storage_errors("connect"):
            if settings.chroma_host:
                client = chromadb.HttpClient(
                    host=settings.chroma_host,
                    port=settings.chroma_port,
                    ssl=settings.chroma_ssl,
                    settings=chroma_settings,
                )
            else:
                client = chromadb.PersistentClient(
                    path=settings.chroma_path, settings=chroma_settings
                )
        return cls(client, settings.chroma_collection, settings.embedding_model)

    @traceable(
        name="save_to_chroma",
        process_inputs=lambda inputs: {
            "video_id": inputs["video_id"],
            "chunks": len(inputs["documents"]),
        },
    )
    def replace_video(
        self,
        video_id: str,
        documents: Sequence[Document],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Store the chunks of one video, replacing any stored earlier.

        Safe to repeat. It is not atomic, so run it again if it fails part way.
        """
        if not documents or len(documents) != len(embeddings):
            raise ValueError("Require a non-empty list with one embedding per document")

        ids = [f"{video_id}:{index}" for index in range(len(documents))]
        vectors: list[Sequence[float] | Sequence[int]] = list(embeddings)
        same_video: Where = {"video_id": video_id}
        # Spelled out because mypy cannot infer this from chromadb's union of dict types.
        at_or_past_end: dict[WhereOperator | LogicalOperator, LiteralValue] = {
            "$gte": len(documents)
        }
        beyond_new_end: Where = {"chunk_index": at_or_past_end}
        leftovers: Where = {"$and": [same_video, beyond_new_end]}
        with _storage_errors(f"save video {video_id}"):
            for start in range(0, len(ids), self._max_batch_size):
                batch = slice(start, start + self._max_batch_size)
                self._collection.upsert(
                    ids=ids[batch],
                    embeddings=vectors[batch],
                    documents=[document.page_content for document in documents[batch]],
                    metadatas=[document.metadata for document in documents[batch]],
                )
            # Remove leftovers from an earlier run that produced more chunks.
            self._collection.delete(where=leftovers)
        logger.info("Stored %d chunks for video %s", len(ids), video_id)

    @traceable(
        name="search_chroma",
        run_type="retriever",
        process_inputs=lambda inputs: {"video_id": inputs["video_id"], "limit": inputs["limit"]},
        process_outputs=lambda result: {"matches": len(result["output"])},
    )
    def search(self, video_id: str, embedding: Sequence[float], limit: int) -> list[dict[str, Any]]:
        """Return the chunks of one video closest to the vector, best first."""
        vectors: list[Sequence[float] | Sequence[int]] = [embedding]
        with _storage_errors(f"search video {video_id}"):
            found = self._collection.query(
                query_embeddings=vectors,
                n_results=limit,
                where={"video_id": video_id},
                include=["documents", "metadatas", "distances"],
            )
        documents = (found["documents"] or [[]])[0]
        metadatas = (found["metadatas"] or [[]])[0]
        distances = (found["distances"] or [[]])[0]
        return [
            {
                "text": text,
                "start_seconds": metadata["start_seconds"],
                "source": metadata["source"],
                # Cosine distance to similarity: higher is closer.
                "score": round(1 - distance, 4),
            }
            for text, metadata, distance in zip(documents, metadatas, distances, strict=True)
        ]

    def get_video(self, video_id: str, limit: int) -> list[dict[str, Any]]:
        """Return chunks across a whole video in order, evenly thinned to ``limit``."""
        with _storage_errors(f"read video {video_id}"):
            found = self._collection.get(
                where={"video_id": video_id}, include=["documents", "metadatas"]
            )
        rows = sorted(
            zip(found["metadatas"] or [], found["documents"] or [], strict=True),
            key=lambda row: int(str(row[0]["chunk_index"])),
        )
        if len(rows) > limit:
            rows = [rows[index * len(rows) // limit] for index in range(limit)]
        return [
            {"text": text, "start_seconds": metadata["start_seconds"]} for metadata, text in rows
        ]
