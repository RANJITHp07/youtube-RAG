import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def document_splitter(documents: list[Document]) -> list[Document]:
    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=300,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return splitter.split_documents(documents)
    except Exception:
        logger.exception("Failed to split documents")
        raise