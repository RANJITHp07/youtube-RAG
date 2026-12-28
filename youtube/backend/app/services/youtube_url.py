"""YouTube URL validation."""

import re
from urllib.parse import parse_qs, urlparse

from app.core.exceptions import InvalidVideoURLError

_WATCH_HOSTS = frozenset({"youtube.com", "www.youtube.com", "m.youtube.com"})
_PATH_PREFIXES = frozenset({"shorts", "embed", "live"})
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")


def parse_video_id(url: str) -> str:
    """Return the 11-character video ID, or raise ``InvalidVideoURLError``."""
    error = InvalidVideoURLError(f"Not a YouTube video URL: {url!r}")
    try:
        parsed = urlparse(url.strip())
        host = parsed.hostname
    except ValueError as exc:
        raise error from exc

    if parsed.scheme not in {"http", "https"}:
        raise error

    parts = [part for part in parsed.path.split("/") if part]
    candidate = ""
    if host == "youtu.be" and len(parts) == 1:
        candidate = parts[0]
    elif host in _WATCH_HOSTS:
        if parts == ["watch"]:
            candidate = parse_qs(parsed.query).get("v", [""])[0]
        elif len(parts) == 2 and parts[0] in _PATH_PREFIXES:
            candidate = parts[1]

    if not _VIDEO_ID.fullmatch(candidate):
        raise error
    return candidate
