"""Lab 7 M2: `def` vs `async def` for /search, 20 concurrent requests, one uvicorn worker.

While the 20 searches run, a probe hits /health every 20 ms: its latency shows whether the
event loop is free. Every search query is unique (no lru_cache hits) and CPU-heavy.

Usage: python bench/lab07_sync_async.py /tmp/web.bin
"""

import asyncio
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

INDEX = sys.argv[1]
FINDEX = str(Path(sys.executable).parent / "findex")


async def burst(base: str) -> tuple[float, list[float], list[float]]:
    async with httpx.AsyncClient(base_url=base, timeout=60) as client:
        await client.get("/search", params={"q": "warmup"})
        probe_lat: list[float] = []
        done = asyncio.Event()

        async def probe() -> None:
            while not done.is_set():
                t = time.perf_counter()
                await client.get("/health")
                probe_lat.append((time.perf_counter() - t) * 1000)
                await asyncio.sleep(0.02)

        async def one(i: int) -> float:
            t = time.perf_counter()
            r = await client.get("/search", params={"q": f"the OR of OR a OR uniq{i}", "k": 10})
            r.raise_for_status()
            return (time.perf_counter() - t) * 1000

        p = asyncio.create_task(probe())
        await asyncio.sleep(0.1)
        t0 = time.perf_counter()
        lat = await asyncio.gather(*(one(i) for i in range(20)))
        wall = time.perf_counter() - t0
        done.set()
        await p
        return wall, list(lat), probe_lat


print(
    "| Route | 20 requests wall (s) | search p50 / max (ms) | /health during burst p50 / max (ms) |"
)
print("|---|---|---|---|")
for mode in ("async def", "def"):
    env = {
        **os.environ,
        "INDEX_PATH": INDEX,
        "ASYNC_SEARCH": "true" if mode == "async def" else "false",
    }
    srv = subprocess.Popen(
        [FINDEX, "serve", "--port", "8011"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            try:
                if httpx.get("http://127.0.0.1:8011/health").status_code == 200:
                    break
            except httpx.TransportError:
                time.sleep(0.1)
        runs = [asyncio.run(burst("http://127.0.0.1:8011")) for _ in range(3)]
        wall = statistics.median(r[0] for r in runs)
        lat = sorted(x for r in runs for x in r[1])
        probe = sorted(x for r in runs for x in r[2])
        print(
            f"| `{mode}` | {wall:.2f} | {statistics.median(lat):.0f} / {max(lat):.0f} |"
            f" {statistics.median(probe):.0f} / {max(probe):.0f} (n={len(probe)}) |",
            flush=True,
        )
    finally:
        srv.terminate()
        srv.wait()
