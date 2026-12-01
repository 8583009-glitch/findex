"""FastAPI application: JSON API + Jinja2 web UI over a saved findex index.

Path of a request: socket -> uvicorn (HTTP parsing, ASGI ``scope``/``receive``/``send``) ->
Starlette (middleware, routing) -> FastAPI (dependency injection, Pydantic validation of query
parameters -> 422 on bad input) -> our route function -> Pydantic response model -> JSON.

    findex serve --port 8000              # or:  uvicorn findex.web.app:create_app --factory
"""

# No `from __future__ import annotations` here: FastAPI resolves route annotations at runtime,
# and `le=max_k` refers to a local variable of create_app() that a string annotation cannot see.
import contextlib
import logging
import math
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup, escape

from findex import __version__
from findex.corpus import read_document_text, read_document_url
from findex.embed import Mode, SemanticIndex, get_embedder, search_mode
from findex.index import Index
from findex.query import QuerySyntaxError, parse
from findex.ranking import (
    SCORERS,
    Snippet,
    count_matches,
    highlight_all,
    make_snippet,
)
from findex.store import load
from findex.tokenize import tokenize
from findex.web.schemas import DocumentResponse, Health, SearchHit, SearchResponse, StatsResponse
from findex.web.settings import Settings, get_settings

log = logging.getLogger("findex.web")
HERE = files("findex.web")
ScorerName = Literal["bm25", "tfidf"]


# --------------------------------------------------------------------------- lifespan + deps
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Runs once per worker process: load the index before the first request."""
    settings: Settings = app.dependency_overrides.get(get_settings, get_settings)()
    app.state.started = time.time()
    app.state.index = None
    app.state.index_error = None
    app.state.sem = None
    app.state.embedder = None
    try:
        app.state.index = load(settings.index_path)
        log.info("loaded %s: %r", settings.index_path, app.state.index)
        _ = app.state.index.numpy  # build the NumPy arrays now, not on the first request
        if SemanticIndex.exists(settings.index_path):
            try:
                app.state.embedder = get_embedder(settings.model_dir)
                app.state.sem = SemanticIndex.load(settings.index_path)
                log.info("semantic search on: %d chunks", app.state.sem.E.shape[0])
            except (FileNotFoundError, RuntimeError) as exc:
                log.warning("semantic search off: %s", exc)
    except (OSError, ValueError, TypeError, EOFError) as exc:  # stay up; /health says 503
        app.state.index_error = f"{type(exc).__name__}: {exc}"
        log.error("could not load index %s: %s", settings.index_path, exc)
    yield
    app.state.index = None


def get_index(request: Request) -> Index:
    index: Index | None = request.app.state.index
    if index is None:
        raise HTTPException(503, detail="index not loaded")
    return index


IndexDep = Annotated[Index, Depends(get_index)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


# --------------------------------------------------------------------------- search core
def run_search(
    request: Request,
    index: Index,
    q: str,
    k: int,
    scorer: ScorerName,
    page: int,
    mode: Mode = "keyword",
) -> tuple[SearchResponse, list[Snippet]]:
    """Shared by the API and the HTML page. CPU-bound: tens of ms for broad OR queries."""
    t0 = time.perf_counter()
    try:
        terms = set(parse(q).terms())
    except QuerySyntaxError as exc:
        if mode == "keyword":
            raise HTTPException(422, detail=f"bad query: {exc}") from exc
        terms = set(tokenize(q))
    sem, embedder = request.app.state.sem, request.app.state.embedder
    if mode != "keyword" and (sem is None or embedder is None):
        raise HTTPException(422, detail=f"mode={mode} unavailable: embeddings not built")
    top = search_mode(index, q, mode, k=k * page, scorer=SCORERS[scorer], sem=sem,
                      embedder=embedder)  # fmt: skip
    total = count_matches(index, q) if mode == "keyword" else len(top)
    hits: list[SearchHit] = []
    snippets: list[Snippet] = []
    for r in top[(page - 1) * k : page * k]:
        text = read_document_text(index.doc_meta[r.doc_id].path)
        if r.chunk_start is not None:
            text = text[r.chunk_start : r.chunk_start + 1200]
        snip = make_snippet(text, terms)
        snippets.append(snip)
        hits.append(
            SearchHit(
                doc_id=r.doc_id,
                title=r.title,
                score=round(r.score, 4),
                snippet=snip.text,
                highlights=list(snip.spans),
            )
        )
    resp = SearchResponse(
        query=q,
        mode=mode,
        scorer=scorer,
        total=total,
        page=page,
        k=k,
        pages=max(1, math.ceil(min(total, k * 100) / k)),
        took_ms=round((time.perf_counter() - t0) * 1000, 2),
        results=hits,
    )
    return resp, snippets


def highlight_html(snippet: Snippet) -> Markup:
    """Escape every piece of document text, wrap matches in <mark>. Never trust corpus text."""
    out: list[str] = []
    pos = 0
    for start, end in snippet.spans:
        out += [
            escape(snippet.text[pos:start]),
            Markup("<mark>"),
            escape(snippet.text[start:end]),
            Markup("</mark>"),
        ]
        pos = end
    out.append(escape(snippet.text[pos:]))
    return Markup("").join(out)


# --------------------------------------------------------------------------- app factory
def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    if not logging.getLogger().handlers:  # uvicorn worker processes start unconfigured
        logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("findex").setLevel(settings.log_level.upper())
    app = FastAPI(
        title="findex",
        version=__version__,
        description="Full-text search over Python API documentation (course project).",
        lifespan=lifespan,
    )
    if settings is not get_settings():
        app.dependency_overrides[get_settings] = lambda: settings
    app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")
    templates = Jinja2Templates(directory=str(HERE / "templates"))

    @app.middleware("http")
    async def request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.request_id = rid
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # Unexpected bug: full traceback to the log with the request id, a clean 500 out.
            log.exception("unhandled error [%s] %s %s", rid, request.method, request.url.path)
            response = JSONResponse(
                {"detail": "internal server error", "request_id": rid}, status_code=500
            )
        response.headers["X-Request-ID"] = rid
        log.debug(
            "[%s] %s %s -> %d in %.1f ms",
            rid,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - t0) * 1000,
        )
        return response

    # ------------------------------------------------------------------ JSON API
    max_k = settings.max_k

    if settings.async_search:  # experiment only, see Settings.async_search

        @app.get("/search", response_model=SearchResponse, tags=["api"])
        async def search_async(  # pyright: ignore[reportUnusedFunction]
            request: Request,
            index: IndexDep,
            q: Annotated[str, Query(min_length=1, max_length=500, description="query")],
            k: Annotated[int, Query(ge=1, le=max_k, description="results per page")] = 10,
            scorer: Annotated[ScorerName, Query(description="ranking function")] = "bm25",
            page: Annotated[int, Query(ge=1, le=100, description="1-based page")] = 1,
            mode: Annotated[Mode, Query(description="keyword | semantic | hybrid")] = "keyword",
        ) -> SearchResponse:
            return run_search(request, index, q, k, scorer, page, mode)[0]

    else:

        @app.get("/search", response_model=SearchResponse, tags=["api"])
        def search_sync(  # pyright: ignore[reportUnusedFunction]
            request: Request,
            index: IndexDep,
            q: Annotated[str, Query(min_length=1, max_length=500, description="query")],
            k: Annotated[int, Query(ge=1, le=max_k, description="results per page")] = 10,
            scorer: Annotated[ScorerName, Query(description="ranking function")] = "bm25",
            page: Annotated[int, Query(ge=1, le=100, description="1-based page")] = 1,
            mode: Annotated[Mode, Query(description="keyword | semantic | hybrid")] = "keyword",
        ) -> SearchResponse:
            """Ranked search. A plain ``def``: FastAPI runs it in a thread pool, so the CPU work
            does not stall the event loop (measured: README, Lab 7)."""
            return run_search(request, index, q, k, scorer, page, mode)[0]

    @app.get("/docs/{doc_id}", response_model=DocumentResponse, tags=["api"])
    def get_document(index: IndexDep, doc_id: int) -> DocumentResponse:  # pyright: ignore[reportUnusedFunction]
        meta = index.doc_meta.get(doc_id)
        if meta is None:
            raise HTTPException(404, detail=f"document {doc_id} not found")
        return DocumentResponse(
            doc_id=doc_id,
            title=meta.title,
            path=meta.path,
            url=read_document_url(meta.path),
            length=index.doc_length(doc_id),
            text=read_document_text(meta.path),
        )

    @app.get("/stats", response_model=StatsResponse, tags=["api"])
    def stats(request: Request, index: IndexDep, cfg: SettingsDep) -> StatsResponse:  # pyright: ignore[reportUnusedFunction]
        path = Path(cfg.index_path)
        return StatsResponse(
            version=__version__,
            index_path=str(path),
            index_bytes=path.stat().st_size if path.exists() else 0,
            documents=index.num_docs,
            terms=len(index),
            postings=sum(len(p) for p in index.postings.values()),
            avg_doc_length=round(index.avg_doc_length, 2),
            positions=index.positions,
            semantic=request.app.state.sem is not None,
            chunks=0 if request.app.state.sem is None else int(request.app.state.sem.E.shape[0]),
            uptime_s=round(time.time() - request.app.state.started, 1),
        )

    @app.get("/health", response_model=Health, tags=["ops"], responses={503: {"model": Health}})
    def health(request: Request) -> Response | Health:  # pyright: ignore[reportUnusedFunction]
        index: Index | None = request.app.state.index
        if index is None or index.num_docs == 0:
            body = Health(status="unavailable", detail=request.app.state.index_error)
            return JSONResponse(body.model_dump(), status_code=503)
        return Health(status="ok", documents=index.num_docs)

    # ------------------------------------------------------------------ HTML UI
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home(  # pyright: ignore[reportUnusedFunction]
        request: Request,
        q: str = "",
        scorer: ScorerName = "bm25",
        page: Annotated[int, Query(ge=1, le=100)] = 1,
        mode: Mode = "keyword",
    ) -> Response:
        ctx: dict[str, object] = {
            "q": q,
            "mode": mode,
            "semantic": request.app.state.sem is not None,
            "scorer": scorer,
            "page": page,
            "error": None,
            "version": __version__,
        }
        index: Index | None = request.app.state.index
        if index is None:
            ctx["error"] = "The index is not loaded yet."
        elif q.strip():
            try:
                resp, snippets = run_search(request, index, q, 10, scorer, page, mode)
                ctx["resp"] = resp
                ctx["rows"] = [
                    (hit, highlight_html(s)) for hit, s in zip(resp.results, snippets, strict=True)
                ]
            except HTTPException as exc:
                ctx["error"] = exc.detail
        return templates.TemplateResponse(request, "search.html", ctx)

    @app.get("/doc/{doc_id}", response_class=HTMLResponse, include_in_schema=False)
    def doc_page(request: Request, index: IndexDep, doc_id: int, q: str = "") -> Response:  # pyright: ignore[reportUnusedFunction]
        meta = index.doc_meta.get(doc_id)
        if meta is None:
            raise HTTPException(404, detail=f"document {doc_id} not found")
        text = read_document_text(meta.path)
        terms: set[str] = set()
        if q.strip():
            with contextlib.suppress(QuerySyntaxError):
                terms = set(parse(q).terms())
        body = highlight_html(highlight_all(text, terms))
        return templates.TemplateResponse(
            request,
            "doc.html",
            {
                "meta": meta,
                "text": body,
                "q": q,
                "url": read_document_url(meta.path),
                "length": index.doc_length(doc_id),
                "scorer": "bm25",
                "mode": "keyword",
                "semantic": request.app.state.sem is not None,
                "version": __version__,
            },
        )

    return app
