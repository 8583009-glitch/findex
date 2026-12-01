"""One measured build in a fresh process (so peak RSS is not polluted by earlier runs).

Prints one JSON line: wall, cpu (self + reaped children), parent peak RSS, merge time.
Usage: python bench/lab05_run.py <corpus> <executor> <workers>
"""

import json
import os
import resource
import sys
import time
from pathlib import Path

from findex.corpus import list_paths
from findex.parallel import build_parallel


def main() -> None:
    corpus, executor, workers = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    paths = list_paths(corpus)
    t_cpu0 = os.times()
    t0 = time.perf_counter()
    index, timings = build_parallel(paths, workers=workers, executor=executor)  # type: ignore[arg-type]
    wall = time.perf_counter() - t0
    t_cpu1 = os.times()
    cpu = sum(t_cpu1[i] - t_cpu0[i] for i in range(4))  # user, sys, children_user, children_sys
    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(
        json.dumps(
            {
                "executor": executor,
                "workers": workers,
                "wall": wall,
                "cpu": cpu,
                "rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                "merge": timings.merge_s,
                "partial": timings.partial_s,
                "docs": index.num_docs,
                "python": sys.version.split()[0],
                "gil": gil,
            }
        )
    )


if __name__ == "__main__":  # required: "spawn" children re-import this module
    main()
