"""Per-request values: shared services, the caller's session and rate limits."""

import hashlib
import re
import secrets
from typing import Annotated, Any

from fastapi import Depends, Request, Response

from app.core.rate_limit import Limit
from app.core.settings import Settings

SESSION_COOKIE = "session_id"
_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")

_MINUTE = 60
_DAY = 86_400


def get_settings_(request: Request) -> Any:
    return request.app.state.settings


def get_embedder(request: Request) -> Any:
    return request.app.state.embedder


def get_store(request: Request) -> Any:
    return request.app.state.store


def get_history(request: Request) -> Any:
    return request.app.state.history


def get_answerer(request: Request) -> Any:
    return request.app.state.answerer


def get_summaries(request: Request) -> Any:
    return request.app.state.summaries


def get_session_id(
    request: Request,
    response: Response,
    settings: Annotated[Settings, Depends(get_settings_)],
) -> str:
    """Identify an anonymous browser by a random cookie, issuing one if needed."""
    token = request.cookies.get(SESSION_COOKIE, "")
    if not _TOKEN.fullmatch(token):
        token = secrets.token_urlsafe(32)
    # Set on every call, so an active session does not expire.
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=settings.session_days * _DAY,
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite="lax",
    )
    # Only the hash is stored, so a leaked database cannot be used to take over sessions.
    return hashlib.sha256(token.encode()).hexdigest()


# Limits go by address, not session: a caller can drop a cookie at will.
def _address(request: Request) -> str:
    # Forwarded headers are left to uvicorn, which only trusts them from known proxies.
    return request.client.host if request.client else "unknown"


def limit_search(request: Request) -> None:
    settings: Settings = request.app.state.settings
    address = f"search:{_address(request)}"
    request.app.state.limiter.check(
        [
            Limit(address, settings.search_per_minute, _MINUTE),
            Limit(address, settings.search_per_day, _DAY),
            # Caps the model bill however many addresses are used.
            Limit("search:all", settings.search_per_day_total, _DAY),
        ]
    )


def limit_ingest(request: Request) -> None:
    settings: Settings = request.app.state.settings
    request.app.state.limiter.check(
        [Limit(f"ingest:{_address(request)}", settings.ingest_per_minute, _MINUTE)]
    )
