"""FastAPI application: ``uvicorn app.api.main:create_app --factory``."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.errors import handle_app_error
from app.api.middleware import limit_all
from app.api.routes import router
from app.core.exceptions import AppError
from app.core.logging import configure_logging
from app.core.rate_limit import RateLimiter
from app.core.settings import Settings, get_settings
from app.database.chat_history import ChatHistory
from app.database.vector_store import VectorStore
from app.services.answering import Answerer
from app.services.embedding import EmbeddingModel
from app.services.summaries import Summaries


def create_app(
    settings: Settings | None = None,
    embedder: EmbeddingModel | None = None,
    store: VectorStore | None = None,
    answerer: Answerer | None = None,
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
        app.state.history = ChatHistory(settings.history_path, settings.session_days)
        app.state.limiter = RateLimiter()
        app.state.answerer = answerer or Answerer.from_settings(settings)
        app.state.embedder = embedder or EmbeddingModel(
            settings.embedding_model, settings.embedding_batch_size
        )
        app.state.summaries = Summaries(
            app.state.history, app.state.answerer, settings.max_context_chunks
        )
        # Load now, so the first request is not slow and a bad model stops startup.
        _ = app.state.embedder.model
        yield
        app.state.summaries.close()

    app = FastAPI(title="YouTube transcript API", version="0.1.0", lifespan=lifespan)
    # Added before CORS, so CORS wraps it and browsers can read a 429.
    app.middleware("http")(limit_all)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        # Lets listed pages send the session cookie.
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
    app.add_exception_handler(AppError, handle_app_error)
    app.include_router(router)
    return app
