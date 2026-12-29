"""Run one chat turn: recall, look up, answer, remember."""

from dataclasses import dataclass
from typing import Any

from langsmith import traceable

from app.core.exceptions import VideoNotIngestedError
from app.core.settings import Settings
from app.database.chat_history import ChatHistory
from app.database.vector_store import VectorStore
from app.services.answering import Answerer
from app.services.embedding import EmbeddingModel
from app.services.hybrid import hybrid_rank

# More than any video has, so keyword search sees every chunk.
_ALL_CHUNKS = 10_000


@dataclass(frozen=True, slots=True)
class SearchResult:
    answer: str
    # Best matches for the question. Empty when the whole video was read.
    passages: list[dict[str, Any]]


@traceable(
    name="answer_question",
    process_inputs=lambda inputs: {"video_id": inputs["video_id"]},
    process_outputs=lambda result: {"passages": len(result.passages)},
)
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
    turns = history.list(session_id, video_id, limit=settings.history_context_turns)
    plan = answerer.plan(question, turns)

    if plan.needs_whole_video:
        passages: list[dict[str, Any]] = []
        context = store.get_video(video_id, settings.max_context_chunks)
    else:
        vector = embedder.embed_query(plan.standalone_question)
        if settings.hybrid_search:
            # The original wording is included in case the rewrite changed a name.
            query = f"{question} {plan.standalone_question}"
            everything = store.search(video_id, vector, _ALL_CHUNKS)
            passages = hybrid_rank(query, everything, settings.search_results)
        else:
            passages = store.search(video_id, vector, settings.search_results)
        context = passages
    if not context:
        raise VideoNotIngestedError(f"No chunks stored for video {video_id}")

    answer = answerer.answer(question, context, turns)
    history.add(session_id, video_id, question, answer, passages)
    return SearchResult(answer=answer, passages=passages)
