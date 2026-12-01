"""robots.txt, fetched once per host and cached."""

from __future__ import annotations

import asyncio
import logging
import urllib.robotparser
from urllib.parse import urlsplit

import httpx

from findex.crawler.fetch import USER_AGENT, fetch

log = logging.getLogger(__name__)


class RobotsCache:
    """``await robots.allowed(url)``.

    One ``RobotFileParser`` per ``scheme://host``. Concurrent first requests to the same
    host share one in-flight fetch (an ``asyncio.Task`` stored in the cache), so robots.txt
    is downloaded exactly once. Policy: 2xx -> obey the file; 4xx -> no rules (allow all);
    5xx / network error -> disallow all (be conservative when the site is unwell).
    """

    def __init__(self, client: httpx.AsyncClient, user_agent: str = USER_AGENT) -> None:
        self.client = client
        self.user_agent = user_agent
        self._cache: dict[str, asyncio.Task[urllib.robotparser.RobotFileParser]] = {}

    async def _load(self, origin: str) -> urllib.robotparser.RobotFileParser:
        parser = urllib.robotparser.RobotFileParser(f"{origin}/robots.txt")
        result = await fetch(self.client, f"{origin}/robots.txt", max_retries=1)
        if result.status is not None and 200 <= result.status < 300 and result.text is not None:
            parser.parse(result.text.splitlines())
        elif result.status is not None and 400 <= result.status < 500:
            parser.parse([])  # no robots.txt: everything allowed
        else:
            parser.parse(["User-agent: *", "Disallow: /"])
        log.info("robots.txt for %s: HTTP %s", origin, result.status)
        return parser

    async def parser(self, url: str) -> urllib.robotparser.RobotFileParser:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        task = self._cache.get(origin)
        if task is None:
            task = self._cache[origin] = asyncio.ensure_future(self._load(origin))
        return await asyncio.shield(task)

    async def allowed(self, url: str) -> bool:
        return (await self.parser(url)).can_fetch(self.user_agent, url)

    async def crawl_delay(self, url: str) -> float | None:
        delay = (await self.parser(url)).crawl_delay(self.user_agent)
        return float(delay) if delay is not None else None
