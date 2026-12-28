import pytest

from app.core.exceptions import InvalidVideoURLError
from app.services.youtube_url import parse_video_id

VIDEO_ID = "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "url",
    [
        f"https://www.youtube.com/watch?v={VIDEO_ID}",
        f"https://youtube.com/watch?v={VIDEO_ID}&t=10s",
        f"https://youtu.be/{VIDEO_ID}?si=abc",
        f"https://www.youtube.com/shorts/{VIDEO_ID}",
        f"https://m.youtube.com/live/{VIDEO_ID}",
    ],
)
def test_accepts_supported_urls(url: str) -> None:
    assert parse_video_id(url) == VIDEO_ID


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not a url",
        "http://[bad",
        f"ftp://youtube.com/watch?v={VIDEO_ID}",
        f"https://evil.com/watch?v={VIDEO_ID}",
        "https://youtube.com/watch?v=short",
        "https://youtube.com/watch",
    ],
)
def test_rejects_other_input(url: str) -> None:
    with pytest.raises(InvalidVideoURLError):
        parse_video_id(url)
