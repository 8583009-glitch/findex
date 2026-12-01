"""Lab 5: serial, threaded and process-based builds must give the *same* index."""

from pathlib import Path

import pytest

from findex.corpus import iter_documents, list_paths
from findex.index import Index, build_index
from findex.parallel import (
    Chunk,
    build_parallel,
    build_partial,
    make_chunks,
    merge,
)
from findex.store import save


def saved_bytes(index: Index, tmp_path: Path, name: str) -> bytes:
    path = tmp_path / f"{name}.bin"
    save(index, path)
    return path.read_bytes()


@pytest.mark.parametrize("positions", [False, True])
def test_serial_merge_identical_to_lab4_build(
    corpus_dir: Path, tmp_path: Path, positions: bool
) -> None:
    paths = list_paths(corpus_dir)
    lab4 = build_index(iter_documents(corpus_dir), positions=positions)
    lab5 = merge([build_partial(Chunk(0, tuple(paths), positions))], positions=positions)
    assert saved_bytes(lab4, tmp_path, "lab4") == saved_bytes(lab5, tmp_path, "lab5")


@pytest.mark.parametrize(("executor", "workers"), [("threads", 3), ("processes", 2), ("serial", 1)])
def test_parallel_builds_byte_identical(
    corpus_dir: Path, tmp_path: Path, executor, workers
) -> None:  # type: ignore[no-untyped-def]
    paths = list_paths(corpus_dir)
    reference = build_index(iter_documents(corpus_dir), positions=True)
    index, timings = build_parallel(
        paths, workers=workers, executor=executor, positions=True, chunks_per_worker=2
    )
    assert saved_bytes(index, tmp_path, executor) == saved_bytes(reference, tmp_path, "ref")
    assert timings.merge_s >= 0


def test_chunks_cover_paths_with_disjoint_ranges() -> None:
    paths = [Path(f"{i}.txt") for i in range(10)]
    chunks = make_chunks(paths, 3)
    assert [c.start for c in chunks] == [0, 4, 7]
    assert [p for c in chunks for p in c.paths] == paths


def test_worker_exception_propagates(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("ok", encoding="utf-8")
    paths = [tmp_path / "a.txt", tmp_path / "missing.txt"]
    with pytest.raises(FileNotFoundError):
        build_parallel(paths, workers=2, executor="processes", chunks_per_worker=1)
