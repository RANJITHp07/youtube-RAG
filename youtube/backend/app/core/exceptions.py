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
