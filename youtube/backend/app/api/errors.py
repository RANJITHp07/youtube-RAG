"""Turns application errors into HTTP responses."""

import logging

from fastapi import Request
from fastapi.responses import JSONResponse

from app.core.exceptions import (
    AnswerError,
    AnswerUnavailableError,
    DeadlineError,
    EmbeddingError,
    HistoryError,
    InvalidVideoURLError,
    RateLimitError,
    TranscriptFetchError,
    TranscriptUnavailableError,
    VectorStoreError,
    VideoNotIngestedError,
)

logger = logging.getLogger(__name__)

# Status and message per error. Infrastructure details stay in the logs.
_ERRORS: dict[type[Exception], tuple[int, str]] = {
    InvalidVideoURLError: (422, "That isn't a YouTube video link."),
    TranscriptUnavailableError: (404, "This video has no transcript we can read."),
    TranscriptFetchError: (502, "YouTube didn't return the transcript. Try again shortly."),
    EmbeddingError: (503, "The service isn't ready. Try again shortly."),
    VectorStoreError: (503, "Storage failed. Try again shortly."),
    VideoNotIngestedError: (404, "Add this video before searching it."),
    HistoryError: (503, "Chat history failed. Try again shortly."),
    DeadlineError: (504, "That took too long. Try again shortly."),
    RateLimitError: (429, "Too many requests. Try again later."),
    AnswerError: (502, "Couldn't get an answer. Try again shortly."),
    AnswerUnavailableError: (503, "Answering questions isn't set up yet."),
}


def describe(exc: Exception) -> tuple[int, str]:
    """Return the status and the message that are safe to send for an error."""
    return _ERRORS.get(type(exc), (500, "Something went wrong."))


def handle_app_error(request: Request, exc: Exception) -> JSONResponse:
    status_code, detail = describe(exc)
    level = logging.ERROR if status_code >= 500 else logging.INFO
    logger.log(level, "%s %s failed: %s", request.method, request.url.path, exc)
    headers = {"Retry-After": str(exc.retry_after)} if isinstance(exc, RateLimitError) else None
    return JSONResponse({"detail": detail}, status_code=status_code, headers=headers)
