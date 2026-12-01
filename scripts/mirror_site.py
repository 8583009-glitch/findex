"""A local HTML mirror of the corpus — the site the Lab 6 crawler is allowed to crawl.

It is *my own* server on 127.0.0.1, so crawling it needs nobody's permission, and it
behaves like a real documentation site on a real network:

* every response is delayed by ``--latency`` seconds (+-30 % jitter) — network round trip;
* ``/robots.txt`` disallows ``/private/``;
* deterministic faults, each only on the FIRST request for a URL (so retries succeed):
  ~3 % of module pages answer ``503``, ~3 % answer ``429`` with ``Retry-After: 1``,
  ~2 % stall for ``--stall`` seconds (longer than the crawler's timeout);
* ``/loop/a`` <-> ``/loop/b`` is a redirect loop and a few links are dead (404).

Pages: ``/`` -> ``/pkg/<package>/`` -> ``/mod/<module>.html``; a module page links to its
package, its parent module and up to 6 sibling modules.

Usage::

    python scripts/mirror_site.py data/pydocs --port 8765 --latency 0.1
"""

from __future__ import annotations

import argparse
import hashlib
import html
import random
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote


def build_site(root: Path) -> tuple[dict[str, list[str]], dict[str, Path]]:
    packages: dict[str, list[str]] = defaultdict(list)
    modules: dict[str, Path] = {}
    for path in sorted(root.rglob("*.txt")):
        name = path.stem
        packages[path.parent.name].append(name)
        modules[name] = path
    return dict(packages), modules


def fault(path: str) -> str | None:
    h = int(hashlib.md5(path.encode()).hexdigest()[:8], 16) % 100
    if not path.startswith("/mod/"):
        return None
    return {0: "503", 1: "503", 2: "503", 3: "429", 4: "429", 5: "429", 6: "stall", 7: "stall"}.get(
        h
    )


class Handler(BaseHTTPRequestHandler):
    server: MirrorServer
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:
        pass

    def send_html(
        self, body: str, status: int = 200, headers: dict[str, str] | None = None
    ) -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        srv = self.server
        lat = srv.latency * (0.7 + 0.6 * random.random())
        time.sleep(lat)
        path = unquote(self.path.split("?", 1)[0])
        with srv.lock:
            srv.hits[path] += 1
            first = srv.hits[path] == 1
            srv.total += 1
        kind = fault(path) if first else None
        if kind == "503":
            return self.send_html("<h1>503 Service Unavailable</h1>", 503)
        if kind == "429":
            return self.send_html("<h1>429 Too Many Requests</h1>", 429, {"Retry-After": "1"})
        if kind == "stall":
            time.sleep(srv.stall)
        if path == "/robots.txt":
            body = b"User-agent: *\nDisallow: /private/\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return None
        if path == "/loop/a":
            return self.send_html("", 302, {"Location": "/loop/b"})
        if path == "/loop/b":
            return self.send_html("", 302, {"Location": "/loop/a"})
        if path in ("/", "/index.html"):
            items = "".join(
                f'<li><a href="/pkg/{quote(p)}/">{html.escape(p)}</a> ({len(m)} modules)</li>'
                for p, m in srv.packages.items()
            )
            extra = (
                '<p><a href="/loop/a">mirror status</a> · <a href="/private/admin">admin</a></p>'
            )
            return self.send_html(
                f"<html><head><title>Python API docs mirror</title></head><body>"
                f"<h1>Python API documentation (local mirror)</h1>{extra}<ul>{items}</ul></body></html>"
            )
        if path.startswith("/pkg/"):
            pkg = path[5:].strip("/")
            mods = srv.packages.get(pkg)
            if mods is None:
                return self.send_html("<h1>404</h1>", 404)
            items = "".join(
                f'<li><a href="/mod/{quote(m)}.html#top">{html.escape(m)}</a></li>' for m in mods
            )
            return self.send_html(
                f"<html><head><title>{html.escape(pkg)} — package</title></head><body>"
                f'<a href="/">all packages</a><h1>{html.escape(pkg)}</h1><ul>{items}</ul>'
                f'<a href="/pkg/{quote(pkg)}/removed-page.html">old link</a></body></html>'
            )
        if path.startswith("/mod/") and path.endswith(".html"):
            name = path[5:-5]
            file = srv.modules.get(name)
            if file is None:
                return self.send_html("<h1>404</h1>", 404)
            pkg = file.parent.name
            siblings = srv.packages[pkg]
            i = siblings.index(name)
            near = siblings[max(0, i - 3) : i] + siblings[i + 1 : i + 4]
            parent = name.rsplit(".", 1)[0]
            links = [f'<a href="/pkg/{quote(pkg)}/">{html.escape(pkg)}</a>']
            if parent in srv.modules and parent != name:
                links.append(f'<a href="/mod/{quote(parent)}.html">{html.escape(parent)}</a>')
            links += [f'<a href="/mod/{quote(m)}.html?b=2&a=1">{html.escape(m)}</a>' for m in near]
            text = file.read_text(encoding="utf-8")
            return self.send_html(
                f"<html><head><title>{html.escape(name)}</title><style>pre{{}}</style>"
                f"<script>var x = 1;</script></head><body>"
                f"<nav>{' · '.join(links)}</nav><h1>{html.escape(name)}</h1>"
                f"<pre>{html.escape(text)}</pre></body></html>"
            )
        return self.send_html("<h1>404 Not Found</h1>", 404)


class MirrorServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256

    def handle_error(self, request: object, client_address: object) -> None:
        # a client that timed out on a stalled page closes the socket: expected, stay quiet
        pass

    def __init__(self, addr: tuple[str, int], root: Path, latency: float, stall: float) -> None:
        super().__init__(addr, Handler)
        self.packages, self.modules = build_site(root)
        self.latency = latency
        self.stall = stall
        self.lock = threading.Lock()
        self.hits: defaultdict[str, int] = defaultdict(int)
        self.total = 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--latency", type=float, default=0.1)
    ap.add_argument("--stall", type=float, default=4.0)
    args = ap.parse_args()
    server = MirrorServer(("127.0.0.1", args.port), args.root, args.latency, args.stall)
    n = sum(len(m) for m in server.packages.values())
    print(
        f"mirror of {n} modules on http://127.0.0.1:{args.port}/ (latency {args.latency}s)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
