"""Who may call the API, and how often.

Each calling program has its own named key, so one can be replaced without
disturbing the rest. Keys suit programs; people would need a login on top.
"""

from __future__ import annotations

import hmac
import math
import time
from collections import OrderedDict
from typing import Annotated, Callable

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from src.logging_config import get_logger

logger = get_logger(__name__)
_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_MAX_CALLERS = 10_000


class RateLimiter:
    """Token bucket: a caller may use a minute's allowance at once, then it refills steadily.

    A fixed count per minute would let twice the limit through around each new minute.
    Kept in memory, so every API copy counts separately. Only the event loop calls it,
    one request at a time, so it needs no lock.
    """

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._capacity = float(per_minute)
        self._per_second = per_minute / 60.0
        self._clock = clock
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def seconds_to_wait(self, caller: str) -> float:
        """Use one request. Returns 0 if allowed, otherwise how long until the next one is."""
        now = self._clock()
        left, seen = self._buckets.get(caller, (self._capacity, now))
        left = min(self._capacity, left + (now - seen) * self._per_second)
        allowed = left >= 1.0
        self._buckets[caller] = (left - 1.0 if allowed else left, now)
        self._buckets.move_to_end(caller)
        if len(self._buckets) > _MAX_CALLERS:
            self._buckets.popitem(last=False)  # quiet the longest, so most likely full again
        return 0.0 if allowed else (1.0 - left) / self._per_second


def _name_for(key: str | None, keys: dict[str, str]) -> str | None:
    """Which client a key belongs to. Every key is compared, so timing gives nothing away."""
    given, found = (key or "").encode(), None
    for name, expected in keys.items():
        if hmac.compare_digest(given, expected.encode()):
            found = name
    return found


async def require_client(
    request: Request, key: Annotated[str | None, Security(_key_header)] = None
) -> None:
    """Let known clients through, within their limit. With no keys configured, anyone may call."""
    container = request.app.state.container
    keys = container.settings.client_keys
    name = _name_for(key, keys)
    address = request.client.host if request.client else "unknown"
    # Wrong guesses count against the address, never against a real client.
    wait = container.rate_limiter.seconds_to_wait(f"client {name}" if name else address)
    if wait:
        logger.warning("Rate limit reached", extra={"client": name or address})
        raise HTTPException(
            429, "Too many requests. Try again shortly.",
            headers={"Retry-After": str(math.ceil(wait))})
    if keys and name is None:
        raise HTTPException(
            401, "Missing or wrong API key", headers={"WWW-Authenticate": "ApiKey"})
    request.state.client = name
