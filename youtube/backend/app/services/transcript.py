"""Fetch YouTube transcripts."""

from collections.abc import Sequence
from dataclasses import dataclass

from langsmith import traceable
from requests import RequestException
from youtube_transcript_api import (
    CouldNotRetrieveTranscript,
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)

from app.core.exceptions import TranscriptFetchError, TranscriptUnavailableError


@dataclass(frozen=True, slots=True)
class Snippet:
    text: str
    start: float


@traceable(
    name="fetch_transcript",
    process_inputs=lambda inputs: {"video_id": inputs["video_id"]},
    process_outputs=lambda snippets: {"snippets": len(snippets)},
)
def fetch_transcript(
    video_id: str,
    languages: Sequence[str],
    api: YouTubeTranscriptApi | None = None,
) -> list[Snippet]:
    """Return the transcript of a video in the first available language."""
    client = api or YouTubeTranscriptApi()
    try:
        fetched = client.fetch(video_id, languages=tuple(languages))
    except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable) as exc:
        raise TranscriptUnavailableError(f"No transcript for video {video_id}") from exc
    except (CouldNotRetrieveTranscript, RequestException) as exc:
        raise TranscriptFetchError(f"Could not fetch transcript for video {video_id}") from exc

    snippets = [
        Snippet(text=text, start=item.start)
        for item in fetched.snippets
        if (text := " ".join(item.text.split()))
    ]
    if not snippets:
        raise TranscriptUnavailableError(f"Transcript for video {video_id} is empty")
    return snippets
