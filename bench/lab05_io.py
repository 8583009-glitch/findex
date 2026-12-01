"""Lab 5 bonus: an I/O-bound job where threads DO scale under the GIL.

A local ThreadingHTTPServer answers each request after 50 ms (simulated network latency);
we fetch 100 URLs with 1..32 threads. While a thread waits in socket.recv the GIL is released.

Usage: python bench/lab05_io.py
"""

import statistics
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LATENCY = 0.05
N_URLS = 100


class Slow(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        time.sleep(LATENCY)
        body = b"x" * 2048
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


class Server(ThreadingHTTPServer):
    request_queue_size = 128  # default listen backlog of 5 drops SYNs at 16+ clients


server = Server(("127.0.0.1", 0), Slow)
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_port}"


def fetch(i: int) -> int:
    with urllib.request.urlopen(f"{base}/page/{i}") as r:
        return len(r.read())


print("| Threads | Wall (s, median of 3) | URLs/s | Speedup |")
print("|---|---|---|---|")
base_wall = None
for n in (1, 2, 4, 8, 16, 32):
    walls = []
    for _ in range(3):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(n) as pool:
            assert sum(pool.map(fetch, range(N_URLS))) == N_URLS * 2048
        walls.append(time.perf_counter() - t0)
    wall = statistics.median(walls)
    base_wall = base_wall or wall
    print(f"| {n} | {wall:.2f} | {N_URLS / wall:.0f} | {base_wall / wall:.1f}× |")
server.shutdown()
