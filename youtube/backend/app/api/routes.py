"""HTTP endpoints."""

import json
import logging
from collections.abc import Iterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Response, status
from fastapi.responses import StreamingResponse

from app.api.dependencies import (
    get_answerer,
    get_embedder,
    get_history,
    get_session_id,
    get_settings_,
    get_store,
    get_summaries,
    limit_ingest,
    limit_search,
)
from app.api.errors import describe
from app.api.schemas import (
    ErrorResponse,
    HistoryResponse,
    SearchRequest,
    SearchResponse,
    VideoRequest,
    VideoResponse,
)
from app.core.exceptions import AppError
from app.core.settings import Settings
from app.database.chat_history import ChatHistory
from app.database.vector_store import VectorStore
from app.services.answering import Answerer
from app.services.embedding import EmbeddingModel
from app.services.ingestion import ingest_video
from app.services.search import answer_question, stream_answer
from app.services.summaries import Summaries
from app.services.youtube_url import parse_video_id

router = APIRouter()
logger = logging.getLogger(__name__)


def _line(event: dict[str, Any]) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


def _events(passages: list[dict[str, Any]], pieces: Iterator[str]) -> Iterator[str]:
    yield _line({"type": "results", "results": passages})
    try:
        for piece in pieces:
            yield _line({"type": "text", "text": piece})
    except AppError as exc:
        # The status is already sent, so the failure travels in the body.
        logger.error("Streaming an answer failed: %s", exc)
        yield _line({"type": "error", "detail": describe(exc)[1]})
    else:
        yield _line({"type": "done"})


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
    summaries: Annotated[Summaries, Depends(get_summaries)],
) -> VideoResponse:
    """Fetch, chunk, embed and store the transcript of one video."""
    result = ingest_video(body.url, settings, embedder, store)
    video_id = parse_video_id(body.url)
    try:
        summaries.start(video_id, store.get_video(video_id))
    except AppError as exc:
        # The video is stored. Its summary is written when first asked for.
        logger.warning("Could not start the summary of video %s: %s", video_id, exc)
    return VideoResponse(video_id=video_id, chunks=len(result.documents))


@router.post(
    "/api/videos/{video_id}/search",
    dependencies=[Depends(limit_search)],
    responses={code: {"model": ErrorResponse} for code in (404, 429, 502, 503, 504)},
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
    summaries: Annotated[Summaries, Depends(get_summaries)],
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
        summaries=summaries,
    )
    return SearchResponse.model_validate({"answer": result.answer, "results": result.passages})


@router.post(
    "/api/videos/{video_id}/search/stream",
    dependencies=[Depends(limit_search)],
    response_class=StreamingResponse,
    responses={code: {"model": ErrorResponse} for code in (404, 429, 502, 503, 504)},
)
def ask_video_streaming(
    video_id: VideoId,
    body: SearchRequest,
    response: Response,
    session_id: SessionId,
    settings: Annotated[Settings, Depends(get_settings_)],
    embedder: Annotated[EmbeddingModel, Depends(get_embedder)],
    store: Annotated[VectorStore, Depends(get_store)],
    history: Annotated[ChatHistory, Depends(get_history)],
    answerer: Annotated[Answerer, Depends(get_answerer)],
    summaries: Annotated[Summaries, Depends(get_summaries)],
) -> StreamingResponse:
    """Like search, but send the answer as it is written, one JSON object per line."""
    passages, pieces = stream_answer(
        video_id,
        session_id,
        body.question,
        settings=settings,
        embedder=embedder,
        store=store,
        history=history,
        answerer=answerer,
        summaries=summaries,
    )
    stream = StreamingResponse(_events(passages, pieces), media_type="application/x-ndjson")
    # A returned response does not get the session cookie by itself.
    stream.raw_headers.extend(
        header for header in response.raw_headers if header[0] == b"set-cookie"
    )
    return stream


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
