"""Command-line entry point: ``uv run python main.py <youtube-url>``."""

import argparse
import logging
import sys

from app.core.exceptions import AppError
from app.core.logging import configure_logging
from app.core.settings import get_settings
from app.services.embedding import EmbeddingModel
from app.services.ingestion import ingest_video

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chunk and embed a YouTube video transcript.")
    parser.add_argument("url", help="YouTube video URL")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    embedder = EmbeddingModel(settings.embedding_model, settings.embedding_batch_size)

    try:
        result = ingest_video(args.url, settings, embedder)
    except AppError as exc:
        logger.error("%s", exc)
        return 1

    dimensions = len(result.embeddings[0])
    print(f"{len(result.documents)} chunks, {dimensions}-dimensional embeddings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
