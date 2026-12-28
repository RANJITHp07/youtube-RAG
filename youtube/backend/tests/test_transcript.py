from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from requests import ConnectionError as RequestsConnectionError
from youtube_transcript_api import TranscriptsDisabled

from app.core.exceptions import TranscriptFetchError, TranscriptUnavailableError
from app.services.transcript import Snippet, fetch_transcript


def _api(*texts: str) -> Mock:
    snippets = [SimpleNamespace(text=text, start=float(i)) for i, text in enumerate(texts)]
    return Mock(fetch=Mock(return_value=SimpleNamespace(snippets=snippets)))


def test_normalises_whitespace_and_drops_blank_snippets() -> None:
    assert fetch_transcript("vid", ["en"], _api("a\nb", "  ", "c")) == [
        Snippet("a b", 0.0),
        Snippet("c", 2.0),
    ]


def test_empty_transcript_is_unavailable() -> None:
    with pytest.raises(TranscriptUnavailableError):
        fetch_transcript("vid", ["en"], _api())


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (TranscriptsDisabled("vid"), TranscriptUnavailableError),
        (RequestsConnectionError(), TranscriptFetchError),
    ],
)
def test_translates_library_errors(raised: Exception, expected: type[Exception]) -> None:
    api = Mock(fetch=Mock(side_effect=raised))
    with pytest.raises(expected):
        fetch_transcript("vid", ["en"], api)
