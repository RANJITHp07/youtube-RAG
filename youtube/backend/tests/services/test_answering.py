from typing import Any
from unittest.mock import Mock

import pytest
from langchain_core.language_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from app.core.exceptions import AnswerError, AnswerUnavailableError
from app.core.settings import Settings
from app.services.answering import Answerer, Plan

TURNS = [{"question": "Who speaks?", "answer": "Ada."}]
PASSAGES = [{"start_seconds": 65, "text": "hello"}]


class FakeLLM(FakeListChatModel):
    seen: list[str]

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        def plan(prompt: Any) -> Plan:
            self.seen.append(prompt.to_string())
            return Plan(standalone_question="What did Ada say?", needs_whole_video=False)

        return RunnableLambda(plan)


def test_planner_sees_earlier_turns() -> None:
    llm = FakeLLM(responses=["unused"], seen=[])

    plan = Answerer(llm).plan("What did they say?", TURNS)

    assert plan.standalone_question == "What did Ada say?"
    assert "Who speaks?" in llm.seen[0]
    assert "Ada." in llm.seen[0]


def test_writes_an_answer() -> None:
    answerer = Answerer(FakeLLM(responses=["At 1:05."], seen=[]))

    assert answerer.answer("When?", PASSAGES, TURNS) == "At 1:05."


def test_model_failure_becomes_answer_error() -> None:
    llm = Mock()
    llm.with_structured_output.return_value = RunnableLambda(Mock(side_effect=TimeoutError()))

    with pytest.raises(AnswerError):
        Answerer(llm).plan("Hi?", [])


def test_overloaded_model_falls_back() -> None:
    busy = Mock(side_effect=RuntimeError("503 UNAVAILABLE"))
    llm = Mock()
    llm.with_structured_output.return_value = RunnableLambda(busy)

    plan = Answerer(llm, FakeLLM(responses=["unused"], seen=[])).plan("Hi?", [])

    assert plan.standalone_question == "What did Ada say?"
    busy.assert_called_once()


def test_streams_pieces_and_falls_back_before_the_first() -> None:
    def busy(_: object) -> str:
        raise RuntimeError("503 UNAVAILABLE")

    llm = Mock()
    llm.with_structured_output.return_value = RunnableLambda(busy)
    llm.with_fallbacks = RunnableLambda(busy).with_fallbacks
    answerer = Answerer(llm, FakeLLM(responses=["At 1:05."], seen=[]))

    pieces = list(answerer.stream("When?", PASSAGES, TURNS))

    assert len(pieces) > 1
    assert "".join(pieces) == "At 1:05."


def test_without_a_key_search_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    answerer = Answerer.from_settings(Settings())

    with pytest.raises(AnswerUnavailableError):
        answerer.plan("Hi?", [])
