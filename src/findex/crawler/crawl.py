"""The crawler: a URL frontier (``asyncio.Queue``) drained by N worker tasks in a ``TaskGroup``.

``crawl(...)`` is an **async generator**: pages are yielded as soon as they are fetched, so the
caller can stream them to disk without ever holding the crawl in memory::

    async for page in crawl(["https://docs.example.org/"], max_pages=200, concurrency=10):
        out.write(json.dumps(page.as_json()) + "\\n")

Politeness is layered: a global semaphore (``concurrency``) caps requests in flight; a
per-host semaphore (``per_host``) and a per-host minimum delay protect each server;
robots.txt is obeyed; only ``allowed_domains`` are followed; and ``max_pages`` is a hard budget.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import httpx

from findex.crawler.fetch import USER_AGENT, FetchResult, fetch
from findex.crawler.robots import RobotsCache

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- URLs
def canonicalize(url: str, base: str | None = None) -> str | None:
    """One spelling per resource, so ``seen`` really prevents duplicates.

    Resolve relative to ``base``; keep only http(s); lowercase scheme and host; drop the
    default port, the ``#fragment`` and a trailing ``/`` (except the root); sort the query.
    Returns ``None`` for URLs we never crawl (mailto:, javascript:, ...).
    """
    if base is not None:
        url = urljoin(base, url)
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        return None
    host = parts.hostname.lower()
    port = parts.port
    if port is not None and (scheme, port) not in (("http", 80), ("https", 443)):
        host = f"{host}:{port}"
    path = parts.path or "/"
    while "//" in path:
        path = path.replace("//", "/")
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    query = urlencode(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    return urlunsplit((scheme, host, path, query, ""))


def host_of(url: str) -> str:
    return urlsplit(url).netloc


# --------------------------------------------------------------------------- HTML
class _Extractor(HTMLParser):
    """Collect <title>, visible text and <a href> with the stdlib parser."""

    SKIP = frozenset({"script", "style", "noscript", "template"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[str] = []
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._in_title:
            self.title_parts.append(data)
        else:
            self.text_parts.append(data)


def parse_html(html: str) -> tuple[str, str, list[str]]:
    """-> (title, text, raw hrefs)."""
    parser = _Extractor()
    parser.feed(html)
    parser.close()
    title = " ".join("".join(parser.title_parts).split())
    text = "\n".join(line for chunk in parser.text_parts if (line := chunk.strip()))
    return title, text, parser.links


# --------------------------------------------------------------------------- results
@dataclass(frozen=True, slots=True)
class Page:
    url: str
    title: str
    text: str
    fetched_at: str  # ISO-8601 UTC

    def as_json(self) -> dict[str, str]:
        return {"url": self.url, "title": self.title, "text": self.text,
                "fetched_at": self.fetched_at}  # fmt: skip


@dataclass(slots=True)
class CrawlStats:
    """Live counters, read by the progress display."""

    started: float = field(default_factory=time.perf_counter)
    pages: int = 0
    fetched: int = 0  # HTTP requests that produced a final result (any status)
    errors: int = 0
    in_flight: int = 0
    queued: int = 0
    skipped_robots: int = 0
    bytes: int = 0
    log: deque[str] = field(default_factory=lambda: deque[str](maxlen=5))

    @property
    def pages_per_s(self) -> float:
        dt = time.perf_counter() - self.started
        return self.pages / dt if dt > 0 else 0.0


@dataclass(slots=True)
class _Host:
    sem: asyncio.Semaphore
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    next_allowed: float = 0.0


Event = Page | FetchResult


class _Crawler:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        max_pages: int,
        concurrency: int,
        per_host: int,
        allowed_domains: set[str],
        min_delay: float,
        timeout: float,
        stats: CrawlStats,
    ) -> None:
        self.client = client
        self.max_pages = max_pages
        self.concurrency = concurrency
        self.per_host = per_host
        self.allowed = allowed_domains
        self.min_delay = min_delay
        self.timeout = timeout
        self.stats = stats
        self.robots = RobotsCache(client)
        self.frontier: asyncio.Queue[str] = asyncio.Queue()
        self.seen: set[str] = set()
        self.global_sem = asyncio.Semaphore(concurrency)
        self.hosts: dict[str, _Host] = {}
        # page budget: a worker books a page before fetching and gives the slot back only if
        # the fetch did not produce a page -> in-flight fetches can never overshoot max_pages
        self.budget = asyncio.Semaphore(max_pages)
        self.done = asyncio.Event()
        self.events: asyncio.Queue[Event | None] = asyncio.Queue()

    def enqueue(self, url: str) -> None:
        if url in self.seen or self.done.is_set():
            return
        host = urlsplit(url).hostname or ""
        if not any(host == d or host.endswith("." + d) for d in self.allowed):
            return
        self.seen.add(url)
        self.frontier.put_nowait(url)
        self.stats.queued = self.frontier.qsize()

    def host(self, url: str) -> _Host:
        key = host_of(url)
        if key not in self.hosts:
            self.hosts[key] = _Host(asyncio.Semaphore(self.per_host))
        return self.hosts[key]

    async def polite_fetch(self, url: str) -> FetchResult:
        host = self.host(url)
        async with self.global_sem, host.sem:
            async with host.lock:  # serialise only the "when may I start" decision
                delay = max(self.min_delay, await self.robots.crawl_delay(url) or 0.0)
                now = asyncio.get_running_loop().time()
                if host.next_allowed > now:
                    await asyncio.sleep(host.next_allowed - now)
                host.next_allowed = asyncio.get_running_loop().time() + delay
            self.stats.in_flight += 1
            try:
                return await fetch(self.client, url, timeout=self.timeout)
            finally:
                self.stats.in_flight -= 1

    async def worker(self) -> None:
        while True:
            url = await self.frontier.get()
            self.stats.queued = self.frontier.qsize()
            try:
                await self.process(url)
            finally:
                self.frontier.task_done()

    async def process(self, url: str) -> None:
        if not await self.robots.allowed(url):
            self.stats.skipped_robots += 1
            log.info("robots.txt disallows %s", url)
            await self.events.put(FetchResult(url, url, None, "", None, 0, 0.0, 0, "robots.txt"))
            return
        await self.budget.acquire()
        result = await self.polite_fetch(url)
        self.stats.fetched += 1
        self.stats.bytes += result.n_bytes
        await self.events.put(result)
        is_html = "html" in result.content_type
        if not result.ok or result.text is None or not is_html:
            self.budget.release()  # the slot was not used for a page
            self.stats.errors += 0 if result.ok else 1
            return
        # Parsing is CPU work on the event loop; it is a few ms per page here. Anything heavier
        # (tokenizing, indexing) is done after the crawl, outside the loop.
        title, text, hrefs = parse_html(result.text)
        page = Page(canonicalize(result.final_url) or url, title or url, text,
                    datetime.now(UTC).isoformat(timespec="seconds"))  # fmt: skip
        self.stats.pages += 1
        await self.events.put(page)
        if self.stats.pages >= self.max_pages:
            self.done.set()
            return
        for href in hrefs:
            link = canonicalize(href, base=result.final_url)
            if link is not None:
                self.enqueue(link)

    async def run(self, seeds: Iterable[str]) -> None:
        for seed in seeds:
            if (url := canonicalize(seed)) is not None:
                self.enqueue(url)
        try:
            async with asyncio.TaskGroup() as tg:
                workers = [tg.create_task(self.worker()) for _ in range(self.concurrency)]
                drained = tg.create_task(self.frontier.join())
                budget = tg.create_task(self.done.wait())
                await asyncio.wait({drained, budget}, return_when=asyncio.FIRST_COMPLETED)
                self.done.set()
                for task in (*workers, drained, budget):
                    task.cancel()  # cancelled children are not errors for a TaskGroup
        finally:
            await self.events.put(None)


async def crawl(
    seeds: Iterable[str],
    *,
    max_pages: int = 200,
    concurrency: int = 10,
    per_host: int = 2,
    allowed_domains: Iterable[str] | None = None,
    min_delay: float = 0.0,
    timeout: float = 10.0,
    client: httpx.AsyncClient | None = None,
    stats: CrawlStats | None = None,
    on_result: Callable[[FetchResult], None] | None = None,
) -> AsyncIterator[Page]:
    """Yield crawled pages as they arrive; stop cleanly at ``max_pages``.

    ``allowed_domains`` defaults to the hosts of the seeds. ``on_result`` (optional callable)
    receives every ``FetchResult`` — the CLI writes them to crawl.log.
    """
    seeds = list(seeds)
    domains = set(allowed_domains or ()) or {urlsplit(s).hostname or "" for s in seeds}
    own_client = client is None
    if client is None:
        client = httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
            max_redirects=5,
            timeout=httpx.Timeout(timeout),
            limits=httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency),
        )
    state = _Crawler(
        client,
        max_pages=max_pages,
        concurrency=concurrency,
        per_host=per_host,
        allowed_domains=domains,
        min_delay=min_delay,
        timeout=timeout,
        stats=stats or CrawlStats(),
    )
    runner = asyncio.create_task(state.run(seeds))
    try:
        while (event := await state.events.get()) is not None:
            if isinstance(event, Page):
                yield event
            elif on_result is not None:
                on_result(event)
        await runner  # re-raise anything that went wrong inside the TaskGroup
    finally:
        if not runner.done():
            runner.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await runner
        if own_client:
            await client.aclose()
