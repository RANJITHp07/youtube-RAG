"""FastAPI application: ``uvicorn app.api.main:create_app --factory``."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.exceptions import (
    AppError,
    EmbeddingError,
    InvalidVideoURLError,
    TranscriptFetchError,
    TranscriptUnavailableError,
    VectorStoreError,
)
from app.core.logging import configure_logging
from app.core.settings import Settings, get_settings
from app.database.vector_store import VectorStore
from app.services.embedding import EmbeddingModel

logger = logging.getLogger(__name__)

# Status and message per error. Infrastructure details stay in the logs.
_ERRORS: dict[type[Exception], tuple[int, str]] = {
    InvalidVideoURLError: (422, "That isn't a YouTube video link."),
    TranscriptUnavailableError: (404, "This video has no transcript we can read."),
    TranscriptFetchError: (502, "YouTube didn't return the transcript. Try again shortly."),
    EmbeddingError: (503, "The service isn't ready. Try again shortly."),
    VectorStoreError: (503, "Saving failed. Try again shortly."),
}


def _handle_app_error(request: Request, exc: Exception) -> JSONResponse:
    status_code, detail = _ERRORS.get(type(exc), (500, "Something went wrong."))
    level = logging.ERROR if status_code >= 500 else logging.INFO
    logger.log(level, "%s %s failed: %s", request.method, request.url.path, exc)
    return JSONResponse({"detail": detail}, status_code=status_code)


def create_app(
    settings: Settings | None = None,
    embedder: EmbeddingModel | None = None,
    store: VectorStore | None = None,
) -> FastAPI:
    """Build the application. Arguments exist so tests can supply their own."""
    if settings is None:
        # LangSmith reads os.environ, which Settings does not fill from .env.
        load_dotenv()
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.store = store or VectorStore.from_settings(settings)
        app.state.embedder = embedder or EmbeddingModel(
            settings.embedding_model, settings.embedding_batch_size
        )
        # Load now, so the first request is not slow and a bad model stops startup.
        _ = app.state.embedder.model
        yield

    app = FastAPI(title="YouTube transcript API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.add_exception_handler(AppError, _handle_app_error)
    app.include_router(router)
    return app
