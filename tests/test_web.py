"""FastAPI routes through TestClient. No real index file: the tiny fixture index is injected
with ``app.dependency_overrides[get_index]``."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from findex.index import Index
from findex.web.app import create_app, get_index
from findex.web.settings import Settings


@pytest.fixture
def client(index: Index, tmp_path: Path) -> Iterator[TestClient]:
    app = create_app(Settings(index_path=tmp_path / "no-such-index.bin"))
    app.dependency_overrides[get_index] = lambda: index
    with TestClient(app) as c:  # `with` runs the lifespan
        yield c


def test_search_ok(client: TestClient) -> None:
    r = client.get("/search", params={"q": '"event loop"', "k": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 2  # asyncio.events and trio ("a global event loop")
    assert body["results"][0]["title"] == "asyncio.events"
    hit = body["results"][0]
    start, end = hit["highlights"][0]
    assert hit["snippet"][start:end].lower() in {"event", "loop"}
    assert r.headers["x-request-id"]


def test_search_pagination(client: TestClient) -> None:
    first = client.get("/search", params={"q": "the OR a", "k": 2, "page": 1}).json()
    second = client.get("/search", params={"q": "the OR a", "k": 2, "page": 2}).json()
    assert first["total"] == second["total"] >= 4
    ids1 = {h["doc_id"] for h in first["results"]}
    ids2 = {h["doc_id"] for h in second["results"]}
    assert len(ids1) == len(ids2) == 2 and not ids1 & ids2


@pytest.mark.parametrize(
    "params",
    [
        {},  # q missing
        {"q": ""},
        {"q": "x", "k": 0},
        {"q": "x", "k": 10_000},
        {"q": "x", "page": 0},
        {"q": "x", "scorer": "pagerank"},
        {"q": "(unclosed"},
    ],
)
def test_search_422(client: TestClient, params: dict[str, object]) -> None:
    r = client.get("/search", params=params)
    assert r.status_code == 422
    assert "detail" in r.json()


def test_document_and_404(client: TestClient) -> None:
    ok = client.get("/docs/0").json()
    assert ok["title"] == "pandas.io.parsers.readers" and "read_csv" in ok["text"]
    missing = client.get("/docs/999")
    assert missing.status_code == 404 and missing.json() == {"detail": "document 999 not found"}
    assert client.get("/docs/not-a-number").status_code == 422


def test_stats(client: TestClient) -> None:
    stats = client.get("/stats").json()
    assert stats["documents"] == 8 and stats["positions"] is True


def test_health_503_when_index_not_loaded(client: TestClient) -> None:
    r = client.get("/health")  # the lifespan could not load no-such-index.bin
    assert r.status_code == 503
    assert r.json()["status"] == "unavailable"


def test_health_ok(client: TestClient, index: Index) -> None:
    client.app.state.index = index  # type: ignore[attr-defined]
    assert client.get("/health").json() == {"status": "ok", "documents": 8, "detail": None}


def test_html_pages(client: TestClient, index: Index) -> None:
    client.app.state.index = index  # type: ignore[attr-defined]
    page = client.get("/", params={"q": "csv"})
    assert page.status_code == 200 and "<mark>" in page.text and "/doc/" in page.text
    doc = client.get("/doc/4", params={"q": "csv"})  # stdlib/csv.txt
    assert doc.status_code == 200 and "<mark>" in doc.text
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/docs").status_code == 200  # OpenAPI UI


def test_snippets_are_escaped(client: TestClient, index: Index) -> None:
    from findex.models import DocMeta

    client.app.state.index = index  # type: ignore[attr-defined]
    assert all("<script" not in m.title for m in index.doc_meta.values())
    assert isinstance(index.doc_meta[0], DocMeta)
    page = client.get("/", params={"q": "csv"})
    assert "<script" not in page.text


def test_unexpected_error_is_clean_500(index: Index, tmp_path: Path) -> None:
    app = create_app(Settings(index_path=tmp_path / "none.bin"))

    def boom() -> Index:
        raise RuntimeError("bug")

    app.dependency_overrides[get_index] = boom
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/stats")
    assert r.status_code == 500
    assert r.json()["detail"] == "internal server error" and r.json()["request_id"]
