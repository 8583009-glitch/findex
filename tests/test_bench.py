"""pytest-benchmark guards (Lab 8): CI fails if these get much slower than the saved baseline.

    pytest tests/test_bench.py --benchmark-only --benchmark-compare \
        --benchmark-compare-fail=mean:100%
"""

from pathlib import Path

import pytest
from pytest_benchmark.fixture import BenchmarkFixture

from findex.corpus import iter_documents, list_paths
from findex.index import Index, build_index
from findex.parallel import build_parallel
from findex.ranking import BM25, ranked_ids


@pytest.fixture(scope="module")
def big_index(corpus_dir: Path) -> Index:
    # the 8-document fixture repeated: enough postings for timings to mean something
    docs = [d._replace(doc_id=i) for i, d in enumerate(list(iter_documents(corpus_dir)) * 150)]
    return build_index(docs)


def test_bench_build_index(benchmark: BenchmarkFixture, corpus_dir: Path) -> None:
    paths = list_paths(corpus_dir) * 50
    index, _ = benchmark(build_parallel, paths, executor="serial")
    assert index.num_docs == 400


@pytest.mark.parametrize("engine", ["python", "numpy"])
def test_bench_search(benchmark: BenchmarkFixture, big_index: Index, engine: str) -> None:
    big_index.numpy  # noqa: B018 - build the arrays outside the timed region
    query = "event OR loop OR coroutine OR the"
    result = benchmark(ranked_ids.__wrapped__, big_index, query, BM25(), 10, engine)
    assert len(result) == 10
