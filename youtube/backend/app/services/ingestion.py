"""Turn one video URL into stored transcript chunks."""

import logging
from dataclasses import dataclass

from langchain_core.documents import Document
from langsmith import traceable

from app.core.settings import Settings
from app.database.vector_store import VectorStore
from app.services.chunking import chunk_transcript
from app.services.embedding import EmbeddingModel
from app.services.transcript import fetch_transcript
from app.services.youtube_url import parse_video_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Chunks and their vectors; ``embeddings[i]`` belongs to ``documents[i]``."""

    documents: list[Document]
    embeddings: list[list[float]]


@traceable(
    name="ingest_video",
    process_inputs=lambda inputs: {"url": inputs["url"]},
    process_outputs=lambda result: {"chunks": len(result.documents)},
)
def ingest_video(
    url: str, settings: Settings, embedder: EmbeddingModel, store: VectorStore
) -> IngestionResult:
    video_id = parse_video_id(url)
    snippets = fetch_transcript(video_id, settings.transcript_languages)
    documents = chunk_transcript(video_id, snippets, settings.chunk_size, settings.chunk_overlap)
    embeddings = embedder.embed_documents([doc.page_content for doc in documents])
    store.replace_video(video_id, documents, embeddings)
    logger.info("Ingested video %s into %d chunks", video_id, len(documents))
    return IngestionResult(documents=documents, embeddings=embeddings)
