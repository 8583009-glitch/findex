"""One polite HTTP GET with a timeout, bounded retries, exponential backoff + jitter."""

from __future__ import annotations

import asyncio
import email.utils
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx

log = logging.getLogger(__name__)

USER_AGENT = (
    "findex-crawler/0.6 (student search-engine project by Nika Voronova; "
    "+https://github.com/8583009-glitch/findex)"
)
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_BODY = 5 * 2**20

Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class FetchResult:
    url: str
    final_url: str
    status: int | None  # None = no HTTP response at all (timeout, connection error, ...)
    content_type: str
    text: str | None
    n_bytes: int
    elapsed: float  # seconds, all attempts included
    attempts: int
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is not None and 200 <= self.status < 300 and self.error is None


def retry_after_seconds(value: str | None, now: float | None = None) -> float | None:
    """``Retry-After`` is either delta-seconds (``"2"``) or an HTTP date."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = email.utils.parsedate_to_datetime(value).timestamp()
    except (TypeError, ValueError):
        return None
    return max(0.0, when - (now if now is not None else time.time()))


def backoff_delay(attempt: int, base: float, cap: float, rng: Callable[[], float]) -> float:
    """Exponential backoff with "full jitter": uniform in [0, base * 2**(attempt-1)]."""
    return min(cap, base * 2 ** (attempt - 1)) * rng()


async def fetch(
    client: httpx.AsyncClient,
    url: str,
    *,
    timeout: float = 10.0,
    max_retries: int = 3,
    backoff_base: float = 0.5,
    backoff_cap: float = 10.0,
    sleep: Sleep = asyncio.sleep,
    rng: Callable[[], float] = random.random,
) -> FetchResult:
    """GET ``url``; never raises for network/HTTP problems — they end up in ``error``.

    Retries (at most ``max_retries`` times) only what can get better by waiting: timeouts,
    transport errors, 429 and 5xx. ``Retry-After`` from the server wins over our own
    backoff. Other 4xx are final. ``asyncio.CancelledError`` is *not* caught: cancellation
    must reach the caller (it is a ``BaseException`` exactly so ``except Exception`` misses it).
    """
    t0 = time.perf_counter()
    attempt = 0
    while True:
        attempt += 1
        wait: float | None = None
        status: int | None = None
        try:
            async with asyncio.timeout(timeout):
                resp = await client.get(url)
                body = resp.content[:MAX_BODY]
        except TimeoutError:
            error = f"timeout after {timeout:g}s"
        except httpx.TooManyRedirects:
            return FetchResult(url, url, None, "", None, 0, time.perf_counter() - t0, attempt,
                               "redirect loop (too many redirects)")  # fmt: skip
        except httpx.TransportError as exc:
            error = f"{type(exc).__name__}: {exc}"
        else:
            status = resp.status_code
            if status not in RETRY_STATUSES:
                ctype = resp.headers.get("content-type", "")
                text = body.decode(resp.encoding or "utf-8", errors="replace")
                return FetchResult(url, str(resp.url), status, ctype, text, len(body),
                                   time.perf_counter() - t0, attempt,
                                   None if status < 400 else f"HTTP {status}")  # fmt: skip
            error = f"HTTP {status}"
            wait = retry_after_seconds(resp.headers.get("retry-after"))
        if attempt > max_retries:
            log.warning("giving up on %s after %d attempts: %s", url, attempt, error)
            return FetchResult(url, url, status, "", None, 0, time.perf_counter() - t0, attempt,
                               error)  # fmt: skip
        delay = wait if wait is not None else backoff_delay(attempt, backoff_base, backoff_cap, rng)
        log.info("retry %d/%d for %s in %.2fs (%s)", attempt, max_retries, url, delay, error)
        await sleep(delay)
