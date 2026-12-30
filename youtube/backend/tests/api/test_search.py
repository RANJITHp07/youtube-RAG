import json
import threading
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.core.exceptions import AnswerError
from app.core.settings import Settings
from app.services.answering import Plan

SEARCH = "/api/videos/dQw4w9WgXcQ/search"
HISTORY = "/api/videos/dQw4w9WgXcQ/history"
PASSAGE = {"text": "hello", "start_seconds": 3, "source": "link", "score": 0.9}


@pytest.fixture
def store() -> Mock:
    return Mock(search=Mock(return_value=[PASSAGE]), keyword_search=Mock(return_value=[]))


@pytest.fixture
def answerer() -> Mock:
    plan = Plan(standalone_question="hi?", needs_whole_video=False)
    return Mock(plan=Mock(return_value=plan), answer=Mock(return_value="Hello."))


@pytest.fixture
def client(store: Mock, answerer: Mock, tmp_path: Path) -> Iterator[TestClient]:
    embedder = Mock(embed_query=Mock(return_value=[1.0]))
    settings = Settings(
        history_path=str(tmp_path / "history.sqlite3"),
        session_cookie_secure=False,
        search_per_minute=3,
        request_timeout_seconds=1,
    )
    with TestClient(create_app(settings, embedder, store, answerer)) as test_client:
        yield test_client


def test_search_returns_passages_and_remembers_them(client: TestClient) -> None:
    response = client.post(SEARCH, json={"question": "hi?"})

    assert response.json() == {"answer": "Hello.", "results": [PASSAGE]}
    turns = client.get(HISTORY).json()["turns"]
    assert [(t["question"], t["results"]) for t in turns] == [("hi?", [PASSAGE])]


def test_each_browser_has_its_own_history(client: TestClient) -> None:
    client.post(SEARCH, json={"question": "hi?"})
    other = TestClient(client.app)

    assert other.get(HISTORY).json() == {"turns": []}


def test_session_cookie_is_hidden_from_scripts(client: TestClient) -> None:
    cookie = client.post(SEARCH, json={"question": "hi?"}).headers["set-cookie"].lower()

    assert "httponly" in cookie
    assert "samesite=lax" in cookie


def test_dropping_the_cookie_does_not_reset_the_limit(client: TestClient) -> None:
    for _ in range(3):
        client.post(SEARCH, json={"question": "hi?"})
    client.cookies.clear()

    response = client.post(SEARCH, json={"question": "hi?"})

    assert response.status_code == 429
    assert int(response.headers["retry-after"]) > 0


def test_history_can_be_cleared(client: TestClient) -> None:
    client.post(SEARCH, json={"question": "hi?"})

    assert client.delete(HISTORY).status_code == 204
    assert client.get(HISTORY).json() == {"turns": []}


def test_unknown_video_is_404(client: TestClient, store: Mock) -> None:
    store.search.return_value = []

    assert client.post(SEARCH, json={"question": "hi?"}).status_code == 404
    assert client.get(HISTORY).json() == {"turns": []}


@pytest.mark.parametrize("question", ["", "   ", "x" * 1001])
def test_rejects_bad_question(client: TestClient, question: str) -> None:
    assert client.post(SEARCH, json={"question": question}).status_code == 422


def test_follow_up_receives_the_earlier_turn(client: TestClient, answerer: Mock) -> None:
    client.post(SEARCH, json={"question": "hi?"})
    client.post(SEARCH, json={"question": "and then?"})

    turns = answerer.plan.call_args.args[1]
    assert [(t["question"], t["answer"]) for t in turns] == [("hi?", "Hello.")]


def test_summary_is_written_once_and_reused(
    client: TestClient, store: Mock, answerer: Mock
) -> None:
    answerer.plan.return_value = Plan(standalone_question="summary", needs_whole_video=True)
    answerer.summarize.return_value = "Notes."
    store.get_video.return_value = [PASSAGE]

    client.post(SEARCH, json={"question": "summarise"})
    client.post(SEARCH, json={"question": "summarise again"})

    answerer.summarize.assert_called_once()
    assert "Notes." in answerer.answer.call_args.args[1][0]["text"]

    # A changed transcript needs a new summary.
    store.get_video.return_value = [{**PASSAGE, "text": "changed"}]
    client.post(SEARCH, json={"question": "summarise"})

    assert answerer.summarize.call_count == 2


def test_summary_reads_the_whole_video(client: TestClient, store: Mock, answerer: Mock) -> None:
    answerer.plan.return_value = Plan(standalone_question="summary", needs_whole_video=True)
    store.get_video.return_value = [PASSAGE]
    answerer.summarize.return_value = "Notes."

    assert client.post(SEARCH, json={"question": "summarise"}).json()["results"] == []
    store.search.assert_not_called()


def test_long_video_is_summarised_in_parts(client: TestClient, store: Mock, answerer: Mock) -> None:
    answerer.plan.return_value = Plan(standalone_question="summary", needs_whole_video=True)
    # One more chunk than two full parts of 80.
    chunks = [{"text": str(index), "start_seconds": index} for index in range(161)]
    store.get_video.return_value = chunks
    answerer.summarize.side_effect = ["first", "second", "third", "combined"]

    client.post(SEARCH, json={"question": "summarise"})

    assert [c.args[0] for c in answerer.summarize.call_args_list] == [
        chunks[:80],
        chunks[80:160],
        chunks[160:],
        [{"text": "first"}, {"text": "second"}, {"text": "third"}],
    ]
    assert "combined" in answerer.answer.call_args.args[1][0]["text"]


def test_model_failure_is_502_and_not_remembered(client: TestClient, answerer: Mock) -> None:
    answerer.answer.side_effect = AnswerError("secret")

    response = client.post(SEARCH, json={"question": "hi?"})

    assert response.status_code == 502
    assert "secret" not in response.text
    assert client.get(HISTORY).json() == {"turns": []}


def _stream(client: TestClient) -> list[dict[str, object]]:
    response = client.post(f"{SEARCH}/stream", json={"question": "hi?"})
    return [json.loads(line) for line in response.text.splitlines()]


def test_streams_the_answer_and_remembers_it(client: TestClient, answerer: Mock) -> None:
    answerer.stream.return_value = iter(["Hel", "lo."])

    response = client.post(f"{SEARCH}/stream", json={"question": "hi?"})

    assert "httponly" in response.headers["set-cookie"].lower()
    assert [json.loads(line) for line in response.text.splitlines()] == [
        {"type": "results", "results": [PASSAGE]},
        {"type": "text", "text": "Hel"},
        {"type": "text", "text": "lo."},
        {"type": "done"},
    ]
    assert [t["answer"] for t in client.get(HISTORY).json()["turns"]] == ["Hello."]


def test_failure_mid_stream_is_reported_and_not_remembered(
    client: TestClient, answerer: Mock
) -> None:
    def broken() -> Iterator[str]:
        yield "Hel"
        raise AnswerError("secret")

    answerer.stream.return_value = broken()

    events = _stream(client)

    assert events[-1]["type"] == "error"
    assert "secret" not in str(events)
    assert client.get(HISTORY).json() == {"turns": []}


def test_unknown_video_fails_before_streaming(client: TestClient, store: Mock) -> None:
    store.search.return_value = []

    assert client.post(f"{SEARCH}/stream", json={"question": "hi?"}).status_code == 404


def test_slow_model_is_504_and_not_remembered(client: TestClient, answerer: Mock) -> None:
    release = threading.Event()
    answerer.answer.side_effect = lambda *args: release.wait(timeout=5)

    response = client.post(SEARCH, json={"question": "hi?"})
    release.set()

    assert response.status_code == 504
    assert client.get(HISTORY).json() == {"turns": []}


def test_slow_stream_ends_with_an_error(client: TestClient, answerer: Mock) -> None:
    release = threading.Event()

    def slow() -> Iterator[str]:
        yield "Hel"
        release.wait(timeout=5)

    answerer.stream.return_value = slow()

    events = _stream(client)
    release.set()

    assert [event["type"] for event in events] == ["results", "text", "error"]


def test_slow_summary_is_finished_for_the_next_request(
    client: TestClient, store: Mock, answerer: Mock
) -> None:
    release = threading.Event()
    answerer.plan.return_value = Plan(standalone_question="summary", needs_whole_video=True)
    answerer.summarize.side_effect = lambda chunks: release.wait(timeout=5) and "Notes."
    store.get_video.return_value = [PASSAGE]

    assert client.post(SEARCH, json={"question": "summarise"}).status_code == 504
    release.set()

    assert client.post(SEARCH, json={"question": "summarise"}).status_code == 200
    answerer.summarize.assert_called_once()


def test_unsaved_video_costs_no_model_call(client: TestClient, store: Mock, answerer: Mock) -> None:
    store.has_video.return_value = False

    assert client.post(SEARCH, json={"question": "hi?"}).status_code == 404
    answerer.plan.assert_not_called()
