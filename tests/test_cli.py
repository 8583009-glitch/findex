import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from findex.cli import app

runner = CliRunner()


@pytest.fixture(scope="module")
def index_file(corpus_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("cli") / "ix.bin"
    result = runner.invoke(app, ["index", str(corpus_dir), "--out", str(out), "--positions"])
    assert result.exit_code == 0, result.output
    return out


def test_index_reports(index_file: Path) -> None:
    assert index_file.stat().st_size > 0


def test_search_table(index_file: Path) -> None:
    result = runner.invoke(app, ["search", str(index_file), '"event loop"'])
    assert result.exit_code == 0
    assert "asyncio.events" in result.stdout


def test_search_json_lines_are_pipeable(index_file: Path) -> None:
    result = runner.invoke(app, ["search", str(index_file), "csv", "--json", "--k", "5"])
    assert result.exit_code == 0
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert {r["title"] for r in rows} >= {"csv", "pandas.io.parsers.readers"}
    assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))


def test_tfidf_scorer(index_file: Path) -> None:
    result = runner.invoke(app, ["search", str(index_file), "coroutine", "--scorer", "tfidf"])
    assert result.exit_code == 0 and "asyncio" in result.stdout


def test_stats(index_file: Path) -> None:
    result = runner.invoke(app, ["stats", str(index_file), "--top", "3"])
    assert result.exit_code == 0
    assert "documents" in result.stdout and "8" in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ["search", "missing.bin", "x"],
        ["stats", "missing.bin"],
        ["index", "no/such/dir", "--out", "x.bin"],
    ],
)
def test_missing_files_exit_2_without_traceback(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert "error:" in result.stderr


def test_bad_query_one_line(index_file: Path) -> None:
    result = runner.invoke(app, ["search", str(index_file), "(a OR"])
    assert result.exit_code == 2
    assert result.stderr.strip().startswith("error: bad query")
    assert result.stdout == ""


def test_verbose_logs_go_to_stderr(index_file: Path) -> None:
    result = runner.invoke(app, ["-v", "search", str(index_file), "csv", "--json"])
    assert "took" in result.stderr
    assert all(line.startswith("{") for line in result.stdout.splitlines())


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0 and "findex" in result.stdout
