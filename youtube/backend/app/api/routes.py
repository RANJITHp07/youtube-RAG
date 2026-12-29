"""HTTP endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, status

from app.api.dependencies import (
    get_answerer,
    get_embedder,
    get_history,
    get_session_id,
    get_settings_,
    get_store,
    limit_ingest,
    limit_search,
)
from app.api.schemas import (
    ErrorResponse,
    HistoryResponse,
    SearchRequest,
    SearchResponse,
    VideoRequest,
    VideoResponse,
)
from app.core.settings import Settings
from app.database.chat_history import ChatHistory
from app.database.vector_store import VectorStore
from app.services.answering import Answerer
from app.services.embedding import EmbeddingModel
from app.services.ingestion import ingest_video
from app.services.search import answer_question
from app.services.youtube_url import parse_video_id

router = APIRouter()


VideoId = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{11}$")]
SessionId = Annotated[str, Depends(get_session_id)]


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# A plain function, so FastAPI runs this slow, blocking work in a thread pool.
@router.post(
    "/api/videos",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(limit_ingest)],
    responses={code: {"model": ErrorResponse} for code in (404, 422, 429, 502, 503)},
)
def add_video(
    body: VideoRequest,
    settings: Annotated[Settings, Depends(get_settings_)],
    embedder: Annotated[EmbeddingModel, Depends(get_embedder)],
    store: Annotated[VectorStore, Depends(get_store)],
) -> VideoResponse:
    """Fetch, chunk, embed and store the transcript of one video."""
    result = ingest_video(body.url, settings, embedder, store)
    return VideoResponse(video_id=parse_video_id(body.url), chunks=len(result.documents))


@router.post(
    "/api/videos/{video_id}/search",
    dependencies=[Depends(limit_search)],
    responses={code: {"model": ErrorResponse} for code in (404, 429, 502, 503)},
)
def ask_video(
    video_id: VideoId,
    body: SearchRequest,
    session_id: SessionId,
    settings: Annotated[Settings, Depends(get_settings_)],
    embedder: Annotated[EmbeddingModel, Depends(get_embedder)],
    store: Annotated[VectorStore, Depends(get_store)],
    history: Annotated[ChatHistory, Depends(get_history)],
    answerer: Annotated[Answerer, Depends(get_answerer)],
) -> SearchResponse:
    """Answer a question about a stored video, remembering the caller's earlier ones."""
    result = answer_question(
        video_id,
        session_id,
        body.question,
        settings=settings,
        embedder=embedder,
        store=store,
        history=history,
        answerer=answerer,
    )
    return SearchResponse.model_validate({"answer": result.answer, "results": result.passages})


@router.get("/api/videos/{video_id}/history", responses={503: {"model": ErrorResponse}})
def read_history(
    video_id: VideoId,
    session_id: SessionId,
    history: Annotated[ChatHistory, Depends(get_history)],
) -> HistoryResponse:
    """Return the caller's earlier questions about one video, oldest first."""
    return HistoryResponse.model_validate({"turns": history.list(session_id, video_id)})


@router.delete(
    "/api/videos/{video_id}/history",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={503: {"model": ErrorResponse}},
)
def clear_history(
    video_id: VideoId,
    session_id: SessionId,
    history: Annotated[ChatHistory, Depends(get_history)],
) -> None:
    """Forget the caller's questions about one video."""
    history.clear(session_id, video_id)
