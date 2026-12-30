from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document

from app.database.vector_store import VectorStore
from app.services.hybrid import hybrid_rank, keyword_ranking


def _passages(*texts: str) -> list[dict[str, str]]:
    return [{"text": text} for text in texts]


def test_keeps_codes_whole() -> None:
    texts = ["error 404 page", "it failed with ERR_404.", "code 0x80070005 appears"]

    assert keyword_ranking("what is err_404?", texts) == [1]
    assert keyword_ranking("0x80070005", texts) == [2]


def test_keeps_indian_language_words_whole() -> None:
    texts = ["ഇത് മലയാളം വീഡിയോ ആണ്", "മലയ പർവ്വതം"]

    assert keyword_ranking("മലയാളം", texts) == [0]
    assert keyword_ranking("हिन्दी।", ["यह हिन्दी है"]) == [0]


def test_ignores_question_words() -> None:
    assert keyword_ranking("what is it about?", ["what it is", "about the video"]) == []


def test_finds_a_name_that_semantic_search_ranked_low() -> None:
    passages = _passages(*[f"general talk {n}" for n in range(30)], "now install Zyntra's tool")

    best = hybrid_rank("what is Zyntra?", passages, limit=4)

    assert passages[-1] in best
    assert best[1:] == passages[:3]


def test_without_word_matches_keeps_semantic_order() -> None:
    passages = _passages("one", "two", "three")

    assert hybrid_rank("unrelated", passages, limit=2) == passages[:2]
    assert hybrid_rank("unrelated", [], limit=2) == []


def test_chroma_returns_every_chunk_for_a_large_limit(tmp_path: Path) -> None:
    client = chromadb.PersistentClient(
        path=str(tmp_path), settings=ChromaSettings(anonymized_telemetry=False)
    )
    store = VectorStore(client, "transcripts", "model")
    documents = [
        Document(
            page_content=str(n),
            metadata={"video_id": "a", "chunk_index": n, "start_seconds": n, "source": "s"},
        )
        for n in range(150)
    ]
    store.replace_video("a", documents, [[1.0, n / 150] for n in range(150)])

    assert len(store.search("a", [1.0, 0.0], 10_000)) == 150
