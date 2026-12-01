"""The ``findex`` command line tool (installed by ``[project.scripts]``).

    findex [-v|-vv] index  <corpus> --out index.bin [--positions] [--limit N]
    findex [-v|-vv] search <index> "<query>" [--k 10] [--scorer bm25|tfidf] [--json]
    findex [-v|-vv] stats  <index> [--top 20]

Results go to **stdout**; progress bars, logs and errors go to **stderr**, so
``findex search ix.bin "q" --json | jq .title`` pipes clean JSON lines.
Logging is configured exactly once, here, in the root callback.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path
from typing import Annotated, Literal, NoReturn

import typer
from rich.console import Console
from rich.live import Live
from rich.logging import RichHandler
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from findex import __version__
from findex.corpus import Document, iter_documents, list_paths
from findex.crawler import CrawlStats, FetchResult, canonicalize, crawl
from findex.embed import (
    DEFAULT_MODEL_DIR,
    Mode,
    SemanticIndex,
    build_embeddings,
    get_embedder,
    search_mode,
)
from findex.index import Index, build_index
from findex.parallel import ExecutorName, build_parallel, default_workers
from findex.query import QuerySyntaxError, parse
from findex.ranking import SCORERS, Snippet, count_matches, make_snippet, read_document_text
from findex.store import load, open_index, save
from findex.tokenize import tokenize
from findex.utils import fmt_mib, peak_rss_bytes

log = logging.getLogger("findex")
out = Console()  # stdout: results
err = Console(stderr=True)  # stderr: progress, logs, errors

app = typer.Typer(
    name="findex",
    help="findex — full-text search over a folder of documents.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    add_completion=False,
)


def fail(message: str, code: int = 1) -> NoReturn:
    """An *expected* error (bad input): one line on stderr, non-zero exit, no traceback."""
    err.print(f"[bold red]error:[/] {escape(message)}")
    raise typer.Exit(code)


def configure_logging(verbosity: int) -> None:
    level = {0: logging.WARNING, 1: logging.INFO}.get(verbosity, logging.DEBUG)
    console = RichHandler(console=err, show_path=False, rich_tracebacks=False)
    console.setLevel(level)  # extra handlers (crawl.log) may want more than the console shows
    logging.basicConfig(
        level=level,
        format="%(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=[console],
        force=True,
    )


def version_callback(value: bool) -> None:
    if value:
        out.print(f"findex {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    verbose: Annotated[
        int, typer.Option("--verbose", "-v", count=True, help="-v: info, -vv: debug (stderr)")
    ] = 0,
    version: Annotated[
        bool,
        typer.Option("--version", callback=version_callback, is_eager=True, help="Show version"),
    ] = False,
) -> None:
    """findex — full-text search over a folder of documents."""
    configure_logging(verbose)


def _load_index(path: Path) -> Index:
    if not path.exists():
        fail(f"index file not found: {path} (build it with `findex index`)", 2)
    try:
        return load(path)
    except (ValueError, TypeError, EOFError) as exc:
        fail(f"cannot read index {path}: {exc}", 2)


def _with_progress(docs: Iterable[Document], progress: Progress, total: int) -> Iterator[Document]:
    task = progress.add_task("indexing", total=total)
    for doc in docs:
        yield doc
        progress.advance(task)


@app.command("index")
def index_cmd(
    corpus: Annotated[Path, typer.Argument(help="folder of .txt/.md files or a .jsonl file")],
    out_path: Annotated[Path, typer.Option("--out", "-o", help="index file: .bin, .pkl, .json")],
    positions: Annotated[bool, typer.Option(help="store token positions (phrases)")] = False,
    limit: Annotated[int | None, typer.Option(min=1, help="only the first N documents")] = None,
    workers: Annotated[
        int | None,
        typer.Option("--workers", "-w", min=1, help="parallel workers [default: all CPUs]"),
    ] = None,
    executor: Annotated[
        ExecutorName, typer.Option(help="how to run build_partial (see README, Lab 5)")
    ] = "processes",
) -> None:
    """Build an index from a corpus and save it."""
    if not corpus.exists():
        fail(f"corpus not found: {corpus}", 2)
    if out_path.suffix not in (".bin", ".pkl", ".pickle", ".json"):
        fail(f"unknown index format {out_path.suffix!r}: use .bin, .pkl or .json", 2)
    n_workers = workers or default_workers()
    t0 = time.perf_counter()
    with Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=err,
    ) as progress:
        if corpus.is_dir():
            paths = list_paths(corpus)[:limit]
            task = progress.add_task(f"indexing ({executor} x{n_workers})", total=len(paths))
            index, _ = build_parallel(
                paths,
                workers=n_workers,
                executor=executor,
                positions=positions,
                on_chunk_done=lambda n: progress.advance(task, n),
            )
        else:  # a single JSON-lines file cannot be split by paths: stream it serially
            docs = _with_progress(islice(iter_documents(corpus), limit), progress, 0)
            index = build_index(docs, positions=positions)
    t_build = time.perf_counter() - t0
    save(index, out_path)
    n_post = sum(len(p) for p in index.postings.values())
    out.print(
        f"indexed [bold]{index.num_docs:,}[/] docs, {len(index):,} terms, {n_post:,} postings "
        f"in {t_build:.2f} s -> {out_path} ({out_path.stat().st_size / 2**20:.1f} MiB), "
        f"peak RSS {fmt_mib(peak_rss_bytes())}"
    )


@app.command("search")
def search_cmd(
    index_path: Annotated[Path, typer.Argument(metavar="INDEX", help="saved index file")],
    query: Annotated[str, typer.Argument(help="e.g. '\"event loop\" (asyncio OR trio) NOT java'")],
    k: Annotated[int, typer.Option("--k", "-k", min=1, max=1000, help="results to show")] = 10,
    scorer: Annotated[Literal["bm25", "tfidf"], typer.Option(help="ranking function")] = "bm25",
    mode: Annotated[
        Mode, typer.Option(help="keyword (Boolean + BM25), semantic (embeddings) or hybrid (RRF)")
    ] = "keyword",
    model: Annotated[Path, typer.Option(help="MiniLM model directory")] = DEFAULT_MODEL_DIR,
    as_json: Annotated[bool, typer.Option("--json", help="JSON lines on stdout")] = False,
) -> None:
    """Search a saved index and show ranked results with snippets."""
    try:
        terms = set(parse(query).terms())
    except QuerySyntaxError as exc:
        if mode == "keyword":
            fail(f"bad query: {exc}", 2)
        terms = set(tokenize(query))
    if not index_path.exists():
        fail(f"index file not found: {index_path} (build it with `findex index`)", 2)
    sem = embedder = None
    if mode != "keyword":
        if not SemanticIndex.exists(index_path):
            fail(f"no embeddings for {index_path}: run `findex embed {index_path}`", 2)
        sem = SemanticIndex.load(index_path)
        try:
            embedder = get_embedder(model)
        except (FileNotFoundError, RuntimeError) as exc:
            fail(str(exc), 2)
    t0 = time.perf_counter()
    with open_index(index_path) as index:
        hits = search_mode(index, query, mode, k=k, scorer=SCORERS[scorer], sem=sem,
                           embedder=embedder)  # fmt: skip
        total = count_matches(index, query) if mode == "keyword" else len(hits)
        took = (time.perf_counter() - t0) * 1000
        rows: list[tuple[int, float, str, str, Snippet]] = []
        for h in hits:
            meta = index.doc_meta[h.doc_id]
            text = read_document_text(meta.path)
            if h.chunk_start is not None:  # semantic: show the best chunk
                text = text[h.chunk_start : h.chunk_start + 1200]
            rows.append((h.doc_id, h.score, h.title, meta.path, make_snippet(text, terms)))
    log.info("%d matches, %d shown, %.1f ms including load", total, len(rows), took)
    if as_json:
        for rank, (doc_id, score, title, path, snip) in enumerate(rows, 1):
            line = {"rank": rank, "doc_id": doc_id, "score": round(score, 4), "title": title,
                    "path": path, "snippet": snip.highlight("[[", "]]")}  # fmt: skip
            print(json.dumps(line, ensure_ascii=False))
        return
    label = scorer if mode == "keyword" else mode
    table = Table(title=f"{total:,} matches for {query!r} ({label})", show_lines=True)
    table.add_column("#", justify="right")
    table.add_column("score", justify="right")
    table.add_column("document", style="bold cyan", no_wrap=True)
    table.add_column("snippet")
    for rank, (_, score, title, _, snip) in enumerate(rows, 1):
        styled = escape(snip.highlight("\0", "\1")).replace("\0", "[bold yellow]")
        table.add_row(str(rank), f"{score:.3f}", escape(title), styled.replace("\1", "[/]"))
    out.print(table)


@app.command("embed")
def embed_cmd(
    index_path: Annotated[Path, typer.Argument(metavar="INDEX", help="saved index file")],
    model: Annotated[Path, typer.Option(help="MiniLM model directory")] = DEFAULT_MODEL_DIR,
    words: Annotated[int, typer.Option(min=16, max=200, help="words per chunk")] = 128,
    max_chunks: Annotated[int, typer.Option(min=1, help="chunks per document")] = 24,
) -> None:
    """Chunk every document and embed the chunks (semantic/hybrid search)."""
    index = _load_index(index_path)
    try:
        embedder = get_embedder(model)
    except (FileNotFoundError, RuntimeError) as exc:
        fail(str(exc), 2)
    t0 = time.perf_counter()
    with Progress(
        TextColumn("[bold]embedding"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
        console=err,
    ) as progress:  # fmt: skip
        task = progress.add_task("docs", total=index.num_docs)
        sem = build_embeddings(index, embedder, words=words, max_chunks=max_chunks,
                               progress=lambda n: progress.advance(task, n))  # fmt: skip
    sem.save(index_path)
    wall = time.perf_counter() - t0
    emb, _ = SemanticIndex.paths(index_path)
    out.print(
        f"embedded [bold]{sem.E.shape[0]:,}[/] chunks of {index.num_docs:,} docs with "
        f"{embedder.model_name} in {wall:.1f} s ({sem.E.shape[0] / wall:.0f} chunks/s) -> "
        f"{emb} ({emb.stat().st_size / 2**20:.1f} MiB)"
    )


def _crawl_panel(stats: CrawlStats, max_pages: int) -> Table:
    t = Table(title="findex crawl", show_header=False, min_width=48)
    t.add_column(style="bold")
    t.add_column(justify="right")
    t.add_row("pages", f"{stats.pages:,} / {max_pages:,}")
    t.add_row("pages/s", f"{stats.pages_per_s:.1f}")
    t.add_row("in flight", str(stats.in_flight))
    t.add_row("errors", str(stats.errors))
    t.add_row("queue depth", f"{stats.queued:,}")
    t.add_row("skipped (robots.txt)", str(stats.skipped_robots))
    t.add_row("downloaded", f"{stats.bytes / 2**20:.1f} MiB")
    for line in stats.log:
        t.add_row("", escape(line))
    return t


async def _run_crawl(
    seed: str,
    out_path: Path,
    log_path: Path,
    *,
    max_pages: int,
    concurrency: int,
    per_host: int,
    delay: float,
    timeout: float,
    allowed: list[str],
    live: bool,
) -> CrawlStats:
    stats = CrawlStats()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # crawl.log: every final status line + every retry/robots message of the crawler loggers
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    crawler_log = logging.getLogger("findex.crawler")
    crawler_log.addHandler(file_handler)
    old_level = crawler_log.level
    crawler_log.setLevel(logging.INFO)
    status_log = logging.getLogger("findex.crawler.status")

    def on_result(r: FetchResult) -> None:
        status = r.error or str(r.status)
        status_log.info(
            "%-34s %8d B %7.0f ms attempts=%d %s",
            status,
            r.n_bytes,
            r.elapsed * 1000,
            r.attempts,
            r.url,
        )
        if not r.ok and r.error != "robots.txt":
            stats.log.append(f"{status}: {r.url}")

    with (
        out_path.open("w", encoding="utf-8") as out_f,
        Live(_crawl_panel(stats, max_pages), console=err, refresh_per_second=4) as view,
    ):
        async for page in crawl(
            [seed],
            max_pages=max_pages,
            concurrency=concurrency,
            per_host=per_host,
            allowed_domains=allowed or None,
            min_delay=delay,
            timeout=timeout,
            stats=stats,
            on_result=on_result,
        ):
            # one JSON line per page, written as it arrives: nothing is buffered in memory
            out_f.write(json.dumps(page.as_json(), ensure_ascii=False) + "\n")
            if live:
                view.update(_crawl_panel(stats, max_pages))
        view.update(_crawl_panel(stats, max_pages))
    crawler_log.removeHandler(file_handler)
    crawler_log.setLevel(old_level)
    file_handler.close()
    return stats


@app.command("crawl")
def crawl_cmd(
    seed: Annotated[str, typer.Argument(help="start URL (only sites you may crawl!)")],
    out_path: Annotated[Path, typer.Option("--out", "-o", help="JSON lines")] = Path(
        "data/crawl.jsonl"
    ),
    max_pages: Annotated[int, typer.Option(min=1, help="page budget")] = 500,
    concurrency: Annotated[int, typer.Option(min=1, max=200, help="requests in flight")] = 10,
    per_host: Annotated[int, typer.Option(min=1, help="requests in flight per host")] = 2,
    delay: Annotated[float, typer.Option(min=0, help="min seconds between requests/host")] = 0.0,
    timeout: Annotated[float, typer.Option(min=0.1, help="seconds per attempt")] = 10.0,
    allow: Annotated[
        list[str] | None, typer.Option(help="allowed domain (repeatable) [default: seed host]")
    ] = None,
    log_path: Annotated[Path, typer.Option("--log", help="per-URL status log")] = Path("crawl.log"),
    debug: Annotated[bool, typer.Option(help="asyncio debug mode: report blocking calls")] = False,
) -> None:
    """Crawl a site politely into JSON lines that `findex index` can read."""
    if canonicalize(seed) is None:
        fail(f"not an http(s) URL: {seed}", 2)
    t0 = time.perf_counter()
    stats = asyncio.run(
        _run_crawl(
            seed,
            out_path,
            log_path,
            max_pages=max_pages,
            concurrency=concurrency,
            per_host=per_host,
            delay=delay,
            timeout=timeout,
            allowed=allow or [],
            live=err.is_terminal,
        ),
        debug=debug,
    )
    wall = time.perf_counter() - t0
    out.print(
        f"crawled [bold]{stats.pages}[/] pages in {wall:.2f} s ({stats.pages / wall:.1f} pages/s),"
        f" {stats.errors} errors, {stats.skipped_robots} skipped by robots.txt"
        f" -> {out_path}; log: {log_path}; peak RSS {fmt_mib(peak_rss_bytes())}"
    )


@app.command("serve")
def serve_cmd(
    index_path: Annotated[
        Path | None, typer.Option("--index", help="index file [env: INDEX_PATH]")
    ] = None,
    host: Annotated[str, typer.Option(help="interface to bind; 0.0.0.0 in containers")] = (
        "127.0.0.1"
    ),
    port: Annotated[int, typer.Option(min=1, max=65535, envvar="PORT")] = 8000,
    workers: Annotated[int, typer.Option(min=1, help="uvicorn worker processes")] = 1,
) -> None:
    """Run the HTTP API and web UI (uvicorn)."""
    import os

    import uvicorn

    if index_path is not None:
        # through the environment, so every uvicorn worker process gets the same settings
        os.environ["INDEX_PATH"] = str(index_path)
    level = logging.getLevelName(logging.getLogger().getEffectiveLevel()).lower()
    uvicorn.run(
        "findex.web.app:create_app",
        factory=True,
        host=host,
        port=port,
        workers=workers,
        log_level="info" if level == "warning" else level,
        proxy_headers=True,
    )


@app.command("stats")
def stats_cmd(
    index_path: Annotated[Path, typer.Argument(metavar="INDEX", help="saved index file")],
    top: Annotated[int, typer.Option(min=1, help="how many frequent terms to list")] = 20,
) -> None:
    """Corpus statistics from a saved index (the Lab 1 numbers)."""
    index = _load_index(index_path)
    cf: Counter[str] = Counter({t: sum(p.tf for p in pl) for t, pl in index.postings.items()})
    summary = Table(title=f"{index_path}", show_header=False)
    summary.add_column(style="bold")
    summary.add_column(justify="right")
    summary.add_row("documents", f"{index.num_docs:,}")
    summary.add_row("tokens", f"{sum(index.doc_lengths.values()):,}")
    summary.add_row("vocabulary", f"{len(index):,}")
    summary.add_row("postings", f"{sum(len(p) for p in index.postings.values()):,}")
    summary.add_row("avg doc length", f"{index.avg_doc_length:,.1f}")
    summary.add_row("positions", "yes" if index.positions else "no")
    summary.add_row("file size", f"{index_path.stat().st_size / 2**20:.1f} MiB")
    out.print(summary)
    terms = Table(title=f"top-{top} terms")
    for col in ("#", "term", "count", "df"):
        terms.add_column(col, justify="right" if col != "term" else "left")
    for rank, (term, n) in enumerate(cf.most_common(top), 1):
        terms.add_row(str(rank), escape(term), f"{n:,}", f"{index.df(term):,}")
    out.print(terms)


if __name__ == "__main__":
    app()
