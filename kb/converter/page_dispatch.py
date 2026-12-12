"""Bound the number of pages being rendered before they reach the API gates."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

_MIB = 1024 * 1024


def available_memory_bytes() -> int | None:
    """Conservative free physical memory, accounting for Linux container limits."""
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                            ("physical", ctypes.c_uint64), ("available", ctypes.c_uint64),
                            ("remaining", ctypes.c_uint64 * 5)]

            info = MemoryStatus()
            info.length = ctypes.sizeof(info)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
                return int(info.available)
            return None
        if sys.platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    try:
                        limit = int(Path("/sys/fs/cgroup/memory.max").read_text(encoding="ascii"))
                        current = int(Path("/sys/fs/cgroup/memory.current").read_text(encoding="ascii"))
                        return min(available, max(0, limit - current))
                    except (OSError, ValueError):
                        return available
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError, AttributeError, TypeError):
        return None


class ProviderPressure:
    """Feedback is per converter. Retry and nested column workers report here too."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._ceiling = 1
        self._limit: int | None = None
        self._last_cut = float("-inf")
        self._resume_at = 0.0
        self._successes = 0

    def capacity(self, ceiling: int) -> int:
        with self._lock:
            self._ceiling = max(1, ceiling)
            return min(self._ceiling, self._limit or self._ceiling)

    def failure(self, kind: str) -> None:
        if kind not in ("rate_limited", "timeout"):
            return
        with self._lock:
            now = self._clock()
            # Coalesce simultaneous failures from the same burst of requests.
            if now - self._last_cut >= 1:
                current = min(self._ceiling, self._limit or self._ceiling)
                self._limit = max(1, current // 2 if kind == "rate_limited" else current - 1)
                self._last_cut = now
            self._successes = 0
            self._resume_at = max(self._resume_at, now + (12 if kind == "rate_limited" else 6))

    def success(self) -> None:
        with self._lock:
            if self._limit is None or self._clock() < self._resume_at:
                return
            self._successes += 1
            if self._successes >= 3:
                self._successes = 0
                self._limit += 1
                if self._limit >= self._ceiling:
                    self._limit = None


def page_window(worker: Any, *, ceiling: int, dpi: int, page_area: float = 612 * 792) -> int:
    """Limit new submissions, never interrupt running work or stall the final page."""
    ceiling = max(1, int(ceiling))
    pressure = getattr(worker, "page_pressure", None)
    if isinstance(pressure, ProviderPressure):
        ceiling = pressure.capacity(ceiling)
    try:
        snapshot = worker.get_global_llm_inflight_snapshot()
        if snapshot.get("effective_limit"):
            ceiling = min(ceiling, max(1, int(snapshot["effective_limit"])))
    except (AttributeError, OSError, ValueError, TypeError):
        pass
    memory = available_memory_bytes()
    if memory is not None:
        # Allow for a raster, masked copy, filters and encoding, plus native page
        # state. Leave headroom for the OS, database and desktop UI.
        pixels = max(1, int(page_area * (max(280, dpi) / 72) ** 2))
        per_page = 64 * _MIB + 14 * pixels
        ceiling = min(ceiling, max(1, (memory - 384 * _MIB) // per_page))
    return max(1, int(ceiling))
