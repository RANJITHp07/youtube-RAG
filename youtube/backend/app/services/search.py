"""Run one chat turn: recall, look up, answer, remember."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from langsmith import traceable

from app.core.deadline import Deadline
from app.core.exceptions import VideoNotIngestedError
from app.core.settings import Settings
from app.database.chat_history import ChatHistory
from app.database.vector_store import VectorStore
from app.services.answering import Answerer
from app.services.embedding import EmbeddingModel
from app.services.hybrid import CANDIDATES, hybrid_rank
from app.services.summaries import Summaries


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


# Both kinds of answer pass through here. The question is traced; the session is not.
@traceable(
    name="answer_question",
    process_inputs=lambda inputs: {
        "video_id": inputs["video_id"],
        "question": inputs["question"],
    },
    # The result is None when the lookup raised.
    process_outputs=lambda result: {"passages": len(result.passages) if result else 0},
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
    summaries: Summaries,
    deadline: Deadline,
) -> _Lookup:
    # Checked first, so a question about an unsaved video costs no model call.
    if not store.has_video(video_id):
        raise VideoNotIngestedError(f"No chunks stored for video {video_id}")
    turns = history.list(session_id, video_id, limit=settings.history_context_turns)
    plan = deadline.run(lambda: answerer.plan(question, turns))

    if plan.needs_whole_video:
        passages: list[dict[str, Any]] = []
        context = store.get_video(video_id)
        if context:
            summary = summaries.get(video_id, context, deadline)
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
    summaries: Summaries,
) -> SearchResult:
    deadline = Deadline(settings.request_timeout_seconds)
    found = _look_up(
        video_id,
        session_id,
        question,
        settings=settings,
        embedder=embedder,
        store=store,
        history=history,
        answerer=answerer,
        summaries=summaries,
        deadline=deadline,
    )
    answer = deadline.run(lambda: answerer.answer(question, found.context, found.turns))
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
    summaries: Summaries,
) -> tuple[list[dict[str, Any]], Iterator[str]]:
    """Look up now, and return the passages with the answer still to be written.

    Lookup errors are raised here, before anything is sent. The turn is remembered
    only once the whole answer has been read.
    """
    deadline = Deadline(settings.request_timeout_seconds)
    found = _look_up(
        video_id,
        session_id,
        question,
        settings=settings,
        embedder=embedder,
        store=store,
        history=history,
        answerer=answerer,
        summaries=summaries,
        deadline=deadline,
    )

    def pieces() -> Iterator[str]:
        written = []
        for piece in deadline.iterate(answerer.stream(question, found.context, found.turns)):
            written.append(piece)
            yield piece
        history.add(session_id, video_id, question, "".join(written), found.passages)

    return found.passages, pieces()
