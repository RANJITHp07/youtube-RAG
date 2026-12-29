"""Split a transcript into overlapping chunks that keep their timestamps."""

from bisect import bisect_right
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable

from app.services.transcript import Snippet

# Prefer sentence ends, then word boundaries.
_SEPARATORS = [". ", "? ", "! ", " ", ""]


@traceable(
    name="chunk_transcript",
    process_inputs=lambda inputs: {
        key: inputs[key] for key in ("video_id", "chunk_size", "chunk_overlap")
    },
    # Sizes and timestamps only, so transcript text is not sent.
    process_outputs=lambda documents: {
        "chunks": [
            {"start_seconds": d.metadata["start_seconds"], "characters": len(d.page_content)}
            for d in documents
        ]
    },
)
def chunk_transcript(
    video_id: str,
    snippets: Sequence[Snippet],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Build chunks of at most ``chunk_size`` characters.

    Each chunk is stamped with the start time of the snippet in which it begins.
    """
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Require 0 <= chunk_overlap < chunk_size")

    # offsets[i] is the character position of snippets[i] in the joined text.
    offsets: list[int] = []
    position = 0
    for snippet in snippets:
        offsets.append(position)
        position += len(snippet.text) + 1

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_SEPARATORS,
        keep_separator="end",
        add_start_index=True,
    )
    documents = splitter.create_documents([" ".join(snippet.text for snippet in snippets)])

    for index, document in enumerate(documents):
        start_index: int = document.metadata.pop("start_index")
        # The splitter reports -1 if it cannot locate a chunk in the source text.
        if start_index < 0:
            raise RuntimeError(f"Could not locate chunk {index} in transcript {video_id}")
        start_seconds = int(snippets[bisect_right(offsets, start_index) - 1].start)
        document.metadata.update(
            video_id=video_id,
            chunk_index=index,
            start_seconds=start_seconds,
            source=f"https://www.youtube.com/watch?v={video_id}&t={start_seconds}s",
        )
    return documents
