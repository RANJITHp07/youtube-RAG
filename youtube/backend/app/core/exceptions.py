"""Errors that callers of this application are expected to handle."""


class AppError(Exception):
    """Base class for all expected application errors."""


class InvalidVideoURLError(AppError):
    """The input is not a recognisable YouTube video URL."""


class TranscriptUnavailableError(AppError):
    """The video has no transcript that can be retrieved."""


class TranscriptFetchError(AppError):
    """Fetching failed for a reason that may be temporary, such as network or blocking."""


class EmbeddingError(AppError):
    """The embedding model could not be loaded."""


class VectorStoreError(AppError):
    """The vector database could not be reached or rejected an operation."""


class VideoNotIngestedError(AppError):
    """The video has no stored chunks to search."""


class HistoryError(AppError):
    """The chat history could not be read or written."""


class AnswerError(AppError):
    """The language model failed to produce an answer."""


class AnswerUnavailableError(AppError):
    """No language model is configured."""


class DeadlineError(AppError):
    """The request ran out of time."""


class RateLimitError(AppError):
    """The caller has sent too many requests."""

    def __init__(self, retry_after: int) -> None:
        super().__init__(f"Rate limit reached, retry in {retry_after}s")
        self.retry_after = retry_after
