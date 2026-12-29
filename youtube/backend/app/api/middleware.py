"""Behaviour applied to every request."""

from collections.abc import Awaitable, Callable

from fastapi import Request, Response

from app.api.errors import handle_app_error
from app.core.exceptions import RateLimitError
from app.core.rate_limit import Limit
from app.core.settings import Settings


async def limit_all(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Cap each address across all routes. Costly routes add tighter limits."""
    # Health checks must not fail because of traffic.
    if request.url.path != "/health":
        settings: Settings = request.app.state.settings
        address = request.client.host if request.client else "unknown"
        try:
            request.app.state.limiter.check(
                [Limit(f"global:{address}", settings.global_per_minute, 60)]
            )
        except RateLimitError as exc:
            # Exception handlers do not catch errors raised in middleware.
            return handle_app_error(request, exc)
    return await call_next(request)
