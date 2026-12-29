"""HTTP endpoints."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request, status

from app.api.schemas import ErrorResponse, VideoRequest, VideoResponse
from app.core.settings import Settings
from app.database.vector_store import VectorStore
from app.services.embedding import EmbeddingModel
from app.services.ingestion import ingest_video
from app.services.youtube_url import parse_video_id

router = APIRouter()


def _settings(request: Request) -> Any:
    return request.app.state.settings


def _embedder(request: Request) -> Any:
    return request.app.state.embedder


def _store(request: Request) -> Any:
    return request.app.state.store


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# A plain function, so FastAPI runs this slow, blocking work in a thread pool.
@router.post(
    "/api/videos",
    status_code=status.HTTP_201_CREATED,
    responses={code: {"model": ErrorResponse} for code in (404, 422, 502, 503)},
)
def add_video(
    body: VideoRequest,
    settings: Annotated[Settings, Depends(_settings)],
    embedder: Annotated[EmbeddingModel, Depends(_embedder)],
    store: Annotated[VectorStore, Depends(_store)],
) -> VideoResponse:
    """Fetch, chunk, embed and store the transcript of one video."""
    result = ingest_video(body.url, settings, embedder, store)
    return VideoResponse(video_id=parse_video_id(body.url), chunks=len(result.documents))
