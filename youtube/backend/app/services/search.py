"""Run one chat turn: recall, look up, answer, remember."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from langsmith import traceable

from app.core.exceptions import VideoNotIngestedError
from app.core.settings import Settings
from app.database.chat_history import ChatHistory
from app.database.vector_store import VectorStore
from app.services.answering import Answerer
from app.services.embedding import EmbeddingModel
from app.services.hybrid import CANDIDATES, hybrid_rank


@dataclass(frozen=True, slots=True)
class SearchResult:
    answer: str
    # Best matches for the question. Empty when the whole video was read.
    passages: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class _Lookup:
    """What the model needs to answer one question."""

    turns: list[dict[str, Any]]
    # Shown to the user as evidence.
    passages: list[dict[str, Any]]
    # Given to the model.
    context: list[dict[str, Any]]


def _summarize(chunks: list[dict[str, Any]], answerer: Answerer, batch_size: int) -> str:
    """Summarise a long video in parts, then combine the notes, so nothing is skipped."""
    if len(chunks) <= batch_size:
        return answerer.summarize(chunks)
    notes = [
        {"text": answerer.summarize(chunks[start : start + batch_size])}
        for start in range(0, len(chunks), batch_size)
    ]
    return answerer.summarize(notes)


def _summary(
    video_id: str,
    chunks: list[dict[str, Any]],
    history: ChatHistory,
    answerer: Answerer,
    batch_size: int,
) -> str:
    """Return the saved summary of a video, writing it on first use."""
    # Adding the video again changes the chunks, which makes the old summary unused.
    source_hash = hashlib.sha256(json.dumps(chunks, sort_keys=True).encode()).hexdigest()
    summary = history.get_summary(video_id, source_hash)
    if summary is None:
        summary = _summarize(chunks, answerer, batch_size)
        history.save_summary(video_id, source_hash, summary)
    return summary


# Both kinds of answer pass through here. The question is traced; the session is not.
@traceable(
    name="answer_question",
    process_inputs=lambda inputs: {
        "video_id": inputs["video_id"],
        "question": inputs["question"],
    },
    process_outputs=lambda result: {"passages": len(result.passages)},
)
def _look_up(
    video_id: str,
    session_id: str,
    question: str,
    *,
    settings: Settings,
    embedder: EmbeddingModel,
    store: VectorStore,
    history: ChatHistory,
    answerer: Answerer,
) -> _Lookup:
    turns = history.list(session_id, video_id, limit=settings.history_context_turns)
    plan = answerer.plan(question, turns)

    if plan.needs_whole_video:
        passages: list[dict[str, Any]] = []
        context = store.get_video(video_id)
        if context:
            summary = _summary(video_id, context, history, answerer, settings.max_context_chunks)
            context = [{"text": f"Notes on the whole video:\n{summary}"}]
    else:
        vector = embedder.embed_query(plan.standalone_question)
        if settings.hybrid_search:
            # The original wording is included in case the rewrite changed a name.
            query = f"{question} {plan.standalone_question}"
            keyword = store.keyword_search(video_id, query, vector, CANDIDATES)
            semantic = store.search(video_id, vector, CANDIDATES)
            passages = hybrid_rank(keyword, semantic, settings.search_results)
        else:
            passages = store.search(video_id, vector, settings.search_results)
        context = passages
    if not context:
        raise VideoNotIngestedError(f"No chunks stored for video {video_id}")
    return _Lookup(turns=turns, passages=passages, context=context)


def answer_question(
    video_id: str,
    session_id: str,
    question: str,
    *,
    settings: Settings,
    embedder: EmbeddingModel,
    store: VectorStore,
    history: ChatHistory,
    answerer: Answerer,
) -> SearchResult:
    found = _look_up(
        video_id,
        session_id,
        question,
        settings=settings,
        embedder=embedder,
        store=store,
        history=history,
        answerer=answerer,
    )
    answer = answerer.answer(question, found.context, found.turns)
    history.add(session_id, video_id, question, answer, found.passages)
    return SearchResult(answer=answer, passages=found.passages)


def stream_answer(
    video_id: str,
    session_id: str,
    question: str,
    *,
    settings: Settings,
    embedder: EmbeddingModel,
    store: VectorStore,
    history: ChatHistory,
    answerer: Answerer,
) -> tuple[list[dict[str, Any]], Iterator[str]]:
    """Look up now, and return the passages with the answer still to be written.

    Lookup errors are raised here, before anything is sent. The turn is remembered
    only once the whole answer has been read.
    """
    found = _look_up(
        video_id,
        session_id,
        question,
        settings=settings,
        embedder=embedder,
        store=store,
        history=history,
        answerer=answerer,
    )

    def pieces() -> Iterator[str]:
        written = []
        for piece in answerer.stream(question, found.context, found.turns):
            written.append(piece)
            yield piece
        history.add(session_id, video_id, question, "".join(written), found.passages)

    return found.passages, pieces()
