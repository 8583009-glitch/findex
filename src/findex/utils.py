"""Small cross-cutting helpers: the ``@timed`` decorator."""

from __future__ import annotations

import functools
import gc
import logging
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

log = logging.getLogger("findex.timing")


def timed[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Log how long each call of ``fn`` took, in milliseconds, at INFO level.

    ``functools.wraps`` copies ``__name__``, ``__qualname__``, ``__doc__``, ``__module__``,
    ``__wrapped__`` ... from ``fn`` to the wrapper. Without it every decorated function would
    be called "wrapper" in logs, tracebacks, ``help()`` and pickling by reference would break.
    """

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            log.info("%s took %.2f ms", fn.__qualname__, (time.perf_counter() - t0) * 1000)

    return wrapper


def peak_rss_bytes() -> int | None:
    """Peak resident set size of this process (no tracing overhead, unlike tracemalloc).

    Linux/macOS: ``getrusage`` (KiB on Linux, bytes on macOS). Windows: ``PeakWorkingSetSize``
    via ``GetProcessMemoryInfo``. ``None`` if neither is available.
    """
    import sys

    try:
        import resource
    except ImportError:  # Windows
        return _peak_rss_windows()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _peak_rss_windows() -> int | None:
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        # ctypes.windll exists only on Windows; typeshed hides it on Linux, so go through Any
        windll: Any = getattr(ctypes, "windll")  # noqa: B009
        handle = windll.kernel32.GetCurrentProcess()
        if not windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return int(counters.PeakWorkingSetSize)
    except (OSError, AttributeError):
        return None


def fmt_mib(n: int | None) -> str:
    return "n/a" if n is None else f"{n / 2**20:.1f} MiB"


@contextmanager
def no_gc() -> Generator[None]:
    """Pause the cyclic GC while we allocate hundreds of thousands of objects that we know are
    not garbage (index build, merge, load).

    Otherwise every ~2000 container allocations trigger a young-generation collection, and
    the older generations get re-scanned as the heap grows: loading the pickle took 1.6 s
    with GC and 0.8 s without (Lab 2); merge 0.4-1.1 s -> see Lab 5.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()
