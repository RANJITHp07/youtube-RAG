"""Answer questions about one video with LangChain, using earlier turns as memory."""

import logging
from collections.abc import Iterator, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langsmith import tracing_context
from pydantic import BaseModel, Field

from app.core.exceptions import AnswerError, AnswerUnavailableError
from app.core.settings import Settings
from app.services.prompts import ANSWER_PROMPT, PLAN_PROMPT, SUMMARY_PROMPT

logger = logging.getLogger(__name__)


class Plan(BaseModel):
    """How to look up the answer to the latest question."""

    standalone_question: str = Field(
        description="The latest question rewritten so it makes sense without the chat."
    )
    needs_whole_video: bool = Field(
        description="True only if answering needs the entire video, such as a summary "
        "or a list of all topics."
    )


def _messages(turns: Sequence[dict[str, Any]]) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    for turn in turns:
        # Turns saved before answers existed have none.
        if turn["answer"]:
            messages += [HumanMessage(turn["question"]), AIMessage(turn["answer"])]
    return messages


def _context(passages: Sequence[dict[str, Any]]) -> str:
    return "\n\n".join(
        # A summary has no single start time.
        f"[{p['start_seconds'] // 60}:{p['start_seconds'] % 60:02d}] {p['text']}"
        if "start_seconds" in p
        else p["text"]
        for p in passages
    )


class Answerer:
    """The two LLM steps: plan the lookup, then write the answer."""

    def __init__(self, llm: BaseChatModel, fallback: BaseChatModel | None = None) -> None:
        planner = llm.with_structured_output(Plan)
        writer: Any = llm
        if fallback is not None:
            planner = planner.with_fallbacks([fallback.with_structured_output(Plan)])
            writer = llm.with_fallbacks([fallback])
        self._planner = PLAN_PROMPT | planner
        self._writer = ANSWER_PROMPT | writer | StrOutputParser()
        self._summarizer = SUMMARY_PROMPT | writer | StrOutputParser()

    @classmethod
    def from_settings(cls, settings: Settings) -> "Answerer":
        """Return a Gemini-backed answerer, or a disabled one without an API key."""
        key = settings.google_api_key
        if key is None or not key.get_secret_value():
            logger.warning("GOOGLE_API_KEY is not set, so search is unavailable")
            return DisabledAnswerer()

        # Imported here because it is slow and only needed when a key exists.
        from langchain_google_genai import ChatGoogleGenerativeAI

        fallback = settings.llm_fallback_model

        def gemini(model: str, attempts: int = 2) -> ChatGoogleGenerativeAI:
            return ChatGoogleGenerativeAI(
                model=model,
                api_key=key,
                timeout=settings.llm_timeout_seconds,
                # Counts attempts in total, the first one included.
                max_retries=attempts,
            )

        if not fallback:
            return cls(gemini(settings.llm_model))
        # With somewhere else to go, retrying a busy model only keeps the user waiting.
        return cls(gemini(settings.llm_model, attempts=1), gemini(fallback))

    def plan(self, question: str, turns: Sequence[dict[str, Any]]) -> Plan:
        result = self._invoke(self._planner, question=question, history=_messages(turns))
        if not isinstance(result, Plan):
            raise AnswerError("The model returned no usable search plan")
        return result

    def summarize(self, passages: Sequence[dict[str, Any]]) -> str:
        """Condense a whole transcript, so later questions need not reread it."""
        text = self._invoke(self._summarizer, context=_context(passages))
        if not text.strip():
            raise AnswerError("The model returned an empty summary")
        return str(text)

    def answer(
        self,
        question: str,
        passages: Sequence[dict[str, Any]],
        turns: Sequence[dict[str, Any]],
    ) -> str:
        text = self._invoke(
            self._writer,
            question=question,
            context=_context(passages),
            history=_messages(turns),
        )
        if not text.strip():
            raise AnswerError("The model returned an empty answer")
        return str(text)

    def stream(
        self,
        question: str,
        passages: Sequence[dict[str, Any]],
        turns: Sequence[dict[str, Any]],
    ) -> Iterator[str]:
        """Like ``answer``, but yield the text in pieces as the model writes it."""
        chunks = self._writer.stream(
            {"question": question, "context": _context(passages), "history": _messages(turns)}
        )
        written = False
        while True:
            try:
                # Set around each step only: the caller may resume this in another thread.
                with tracing_context(enabled=False):
                    chunk = next(chunks, None)
            except Exception as exc:
                raise AnswerError(
                    f"Language model call failed: {type(exc).__name__}: {exc}"
                ) from exc
            if chunk is None:
                break
            if chunk:
                written = written or bool(chunk.strip())
                yield chunk
        if not written:
            raise AnswerError("The model returned an empty answer")

    @staticmethod
    def _invoke(chain: Any, **inputs: Any) -> Any:
        try:
            # Prompts hold questions and transcript text, so they are not sent to LangSmith.
            with tracing_context(enabled=False):
                return chain.invoke(inputs)
        # Provider libraries raise many unrelated types; all mean the same to a caller.
        except Exception as exc:
            raise AnswerError(f"Language model call failed: {type(exc).__name__}: {exc}") from exc


class DisabledAnswerer(Answerer):
    """Stands in when no API key is set, so the rest of the API still works."""

    def __init__(self) -> None:
        pass

    def plan(self, question: str, turns: Sequence[dict[str, Any]]) -> Plan:
        raise AnswerUnavailableError("GOOGLE_API_KEY is not set")

    def summarize(self, passages: Sequence[dict[str, Any]]) -> str:
        raise AnswerUnavailableError("GOOGLE_API_KEY is not set")
