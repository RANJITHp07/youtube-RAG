"""Command-line entry point: ``uv run python main.py <youtube-url>``."""

import argparse
import logging
import sys

from app.core.exceptions import AppError
from app.core.logging import configure_logging
from app.core.settings import Settings, get_settings
from app.database.vector_store import VectorStore
from app.services.embedding import EmbeddingModel
from app.services.ingestion import ingest_video

logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Store a YouTube video transcript.")
    parser.add_argument("url", help="YouTube video URL")
    return parser.parse_args(argv)


def _run(args: argparse.Namespace, settings: Settings) -> None:
    store = VectorStore.from_settings(settings)
    embedder = EmbeddingModel(settings.embedding_model, settings.embedding_batch_size)
    result = ingest_video(args.url, settings, embedder, store)
    print(f"Stored {len(result.documents)} chunks")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)

    try:
        _run(args, settings)
    except AppError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
