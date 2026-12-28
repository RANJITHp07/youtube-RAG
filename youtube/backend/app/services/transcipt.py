import logging
from langchain_community.document_loaders import YoutubeLoader
from langchain_core.documents import Document
from .ingestion import document_splitter

logger = logging.getLogger(__name__)


def extract_transcript(yt_url: str) -> list[Document]:
    """Extract transcript from a YouTube video and split it into chunks."""
    try:
        loader = YoutubeLoader.from_youtube_url(
            yt_url,
            add_video_info=True,
            language=["en"],
        )
        documents = loader.load()
        return document_splitter(documents)
    except Exception:
        logger.exception("Failed to extract transcript for %s", yt_url)
        raise


