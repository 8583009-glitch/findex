"""Crawler tests: everything through httpx.MockTransport — no network, no sleeping."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import httpx
import pytest

from findex.crawler import USER_AGENT, RobotsCache, canonicalize, crawl, fetch
from findex.crawler.crawl import parse_html
from findex.crawler.fetch import retry_after_seconds

Handler = Callable[[httpx.Request], httpx.Response]


def client_for(handler: Handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        max_redirects=5,
    )


class FakeSleep:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def run_fetch(handler: Handler, url: str = "http://site.test/a", **kw: object):  # type: ignore[no-untyped-def]
    sleep = FakeSleep()

    async def go():  # type: ignore[no-untyped-def]
        async with client_for(handler) as client:
            return await fetch(client, url, sleep=sleep, rng=lambda: 1.0, **kw)  # type: ignore[arg-type]

    return asyncio.run(go()), sleep


def test_fetch_ok_sends_user_agent() -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.headers["user-agent"])
        return httpx.Response(200, html="<p>hi</p>")

    res, sleep = run_fetch(handler)
    assert res.ok and res.text == "<p>hi</p>" and res.attempts == 1
    assert seen == [USER_AGENT] and sleep.calls == []


def test_retries_5xx_with_exponential_backoff_then_succeeds() -> None:
    calls = iter([503, 502, 200])

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(next(calls), text="x")

    res, sleep = run_fetch(handler, backoff_base=0.5)
    assert res.ok and res.attempts == 3
    assert sleep.calls == [0.5, 1.0]  # base * 2**(attempt-1) * jitter (rng fixed to 1.0)


def test_retry_after_is_honoured() -> None:
    calls = iter([429, 200])

    def handler(req: httpx.Request) -> httpx.Response:
        status = next(calls)
        return httpx.Response(status, headers={"Retry-After": "7"} if status == 429 else {})

    res, sleep = run_fetch(handler)
    assert res.ok and sleep.calls == [7.0]


def test_gives_up_after_three_retries() -> None:
    res, sleep = run_fetch(lambda req: httpx.Response(500))
    assert not res.ok and res.attempts == 4 and res.error == "HTTP 500"
    assert len(sleep.calls) == 3


@pytest.mark.parametrize("status", [400, 403, 404, 410])
def test_no_retry_on_other_4xx(status: int) -> None:
    res, sleep = run_fetch(lambda req: httpx.Response(status))
    assert res.status == status and res.attempts == 1 and sleep.calls == []


def test_timeout_is_retried() -> None:
    calls = {"n": 0}

    async def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            await asyncio.sleep(1)
        return httpx.Response(200, text="late but fine")

    res, _ = run_fetch(handler, timeout=0.05)  # type: ignore[arg-type]
    assert res.ok and res.attempts == 2


def test_redirect_loop_is_an_error_not_a_retry() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        nxt = "/b" if req.url.path == "/a" else "/a"
        return httpx.Response(302, headers={"Location": nxt})

    res, sleep = run_fetch(handler)
    assert res.error is not None and "redirect loop" in res.error
    assert sleep.calls == []


def test_retry_after_http_date() -> None:
    assert retry_after_seconds("Wed, 21 Oct 2015 07:28:00 GMT", now=1445412470.0) == 10.0
    assert retry_after_seconds("3") == 3.0
    assert retry_after_seconds("garbage") is None


@pytest.mark.parametrize(
    ("raw", "base", "expected"),
    [
        ("HTTP://Example.COM:80/a/b/#frag", None, "http://example.com/a/b"),
        ("https://example.com:443", None, "https://example.com/"),
        ("/x?b=2&a=1", "http://h.test/dir/page", "http://h.test/x?a=1&b=2"),
        ("../up", "http://h.test/a/b/c", "http://h.test/a/up"),
        ("http://h.test:8080//a//b/", None, "http://h.test:8080/a/b"),
        ("mailto:me@x.org", None, None),
        ("javascript:void(0)", None, None),
    ],
)
def test_canonicalize(raw: str, base: str | None, expected: str | None) -> None:
    assert canonicalize(raw, base) == expected


def test_parse_html_skips_scripts() -> None:
    title, text, links = parse_html(
        "<html><head><title> Hi  there </title><script>var x=1</script></head>"
        '<body><p>Body text</p><a href="/a">A</a><style>p{}</style></body></html>'
    )
    assert title == "Hi there" and "var x" not in text and "Body text" in text
    assert links == ["/a"]


# ----------------------------------------------------------------- a whole mock site
SITE = {
    "/robots.txt": "User-agent: *\nDisallow: /private/\n",
    "/": '<title>home</title><a href="/p1">1</a><a href="/p2#x">2</a><a href="/private/s">s</a>'
    '<a href="http://other.test/evil">off-site</a><a href="/p1/">dup</a>',
    "/p1": '<title>p1</title><a href="/p3">3</a><a href="/">home</a>',
    "/p2": '<title>p2</title><a href="/p3?b=1&a=2">3q</a><a href="/missing">dead</a>',
    "/p3": "<title>p3</title>",
    "/p3?a=2&b=1": "<title>p3q</title>",
    "/private/s": "<title>secret</title>",
}


def site_handler(log: list[str]) -> Handler:
    def handler(req: httpx.Request) -> httpx.Response:
        key = req.url.path + (f"?{req.url.query.decode()}" if req.url.query else "")
        log.append(f"{req.url.host}{key}")
        if key not in SITE:
            return httpx.Response(404, text="nope")
        ctype = "text/plain" if key == "/robots.txt" else "text/html"
        return httpx.Response(200, text=SITE[key], headers={"content-type": ctype})

    return handler


def run_crawl(max_pages: int, concurrency: int = 4) -> tuple[list[str], list[str]]:
    log: list[str] = []

    async def go() -> list[str]:
        async with client_for(site_handler(log)) as client:
            return [p.url async for p in crawl(["http://site.test/"], max_pages=max_pages,
                                               concurrency=concurrency, client=client)]  # fmt: skip

    return asyncio.run(go()), log


def test_crawl_whole_site_politely() -> None:
    pages, log = run_crawl(max_pages=100)
    assert sorted(pages) == sorted(
        ["http://site.test/", "http://site.test/p1", "http://site.test/p2",
         "http://site.test/p3", "http://site.test/p3?a=2&b=1"]
    )  # fmt: skip
    fetched = [entry for entry in log if entry != "site.test/robots.txt"]
    assert len(fetched) == len(set(fetched)), "a URL was fetched twice"
    assert log.count("site.test/robots.txt") == 1
    assert not any("private" in e or "other.test" in e for e in log)


@pytest.mark.parametrize("concurrency", [1, 3, 10])
def test_crawl_stops_at_max_pages(concurrency: int) -> None:
    pages, _ = run_crawl(max_pages=2, concurrency=concurrency)
    assert len(pages) == 2


def test_robots_unreachable_means_disallow() -> None:
    async def go() -> bool:
        async with client_for(lambda req: httpx.Response(503)) as client:
            robots = RobotsCache(client)
            return await robots.allowed("http://down.test/page")

    assert asyncio.run(go()) is False
