import threading
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.core.exceptions import TranscriptUnavailableError, VectorStoreError
from app.core.settings import Settings
from app.services import ingestion
from app.services.transcript import Snippet

URL = "https://youtu.be/dQw4w9WgXcQ"


@pytest.fixture
def store() -> Mock:
    return Mock(get_video=Mock(return_value=[{"text": "hello", "start_seconds": 0}]))


@pytest.fixture
def fetch(monkeypatch: pytest.MonkeyPatch) -> Mock:
    fake = Mock(return_value=[Snippet("hello", 0)])
    monkeypatch.setattr(ingestion, "fetch_transcript", fake)
    return fake


@pytest.fixture
def answerer() -> Mock:
    return Mock(summarize=Mock(return_value="Notes."))


@pytest.fixture
def client(store: Mock, answerer: Mock, fetch: Mock, tmp_path: Path) -> Iterator[TestClient]:
    embedder = Mock(embed_documents=Mock(return_value=[[1.0]]))
    with TestClient(
        create_app(Settings(history_path=str(tmp_path / "h.sqlite3")), embedder, store, answerer)
    ) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_adds_a_video(client: TestClient, store: Mock) -> None:
    response = client.post("/api/videos", json={"url": URL})

    assert response.status_code == 201
    assert response.json() == {"video_id": "dQw4w9WgXcQ", "chunks": 1}
    store.replace_video.assert_called_once()


def test_adding_a_video_writes_its_summary(client: TestClient, answerer: Mock) -> None:
    written = threading.Event()

    def summarize(chunks: object) -> str:
        written.set()
        return "Notes."

    answerer.summarize.side_effect = summarize

    client.post("/api/videos", json={"url": URL})

    assert written.wait(timeout=5)


@pytest.mark.parametrize("body", [{}, {"url": ""}, {"url": "nonsense"}])
def test_rejects_bad_input(client: TestClient, body: dict[str, str]) -> None:
    assert client.post("/api/videos", json=body).status_code == 422


def test_missing_transcript_is_404(client: TestClient, fetch: Mock) -> None:
    fetch.side_effect = TranscriptUnavailableError("none")

    assert client.post("/api/videos", json={"url": URL}).status_code == 404


def test_storage_failure_hides_internal_details(client: TestClient, store: Mock) -> None:
    store.replace_video.side_effect = VectorStoreError("secret/path")

    response = client.post("/api/videos", json={"url": URL})

    assert response.status_code == 503
    assert "secret" not in response.text


def test_only_listed_origins_are_allowed(client: TestClient) -> None:
    allowed = client.get("/health", headers={"Origin": "http://localhost:3000"})
    other = client.get("/health", headers={"Origin": "http://evil.example"})

    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-origin" not in other.headers


def test_global_limit_covers_every_route_except_health(store: Mock, tmp_path: Path) -> None:
    settings = Settings(history_path=str(tmp_path / "h.sqlite3"), global_per_minute=1)
    origin = {"Origin": "http://localhost:3000"}
    with TestClient(create_app(settings, Mock(), store)) as client:
        client.get("/api/videos/dQw4w9WgXcQ/history")

        response = client.get("/api/videos/dQw4w9WgXcQ/history", headers=origin)

        assert response.status_code == 429
        assert int(response.headers["retry-after"]) > 0
        assert response.headers["access-control-allow-origin"] == origin["Origin"]
        assert client.get("/health").status_code == 200
