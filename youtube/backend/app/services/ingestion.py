"""Turn one video URL into embedded transcript chunks."""

import logging
from dataclasses import dataclass

from langchain_core.documents import Document

from app.core.settings import Settings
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


def ingest_video(url: str, settings: Settings, embedder: EmbeddingModel) -> IngestionResult:
    video_id = parse_video_id(url)
    snippets = fetch_transcript(video_id, settings.transcript_languages)
    documents = chunk_transcript(video_id, snippets, settings.chunk_size, settings.chunk_overlap)
    embeddings = embedder.embed_documents([doc.page_content for doc in documents])
    logger.info("Ingested video %s into %d chunks", video_id, len(documents))
    return IngestionResult(documents=documents, embeddings=embeddings)
