from __future__ import annotations

from collections import OrderedDict, deque
import math
import os
import threading
import time
from typing import Callable

from fastapi import HTTPException, Request

from api.security import auth_settings, request_has_management_access, request_is_authenticated
from kb.config import Settings

_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}
_DEFAULT_PRODUCTION_RPM = 20
_WINDOW_SECONDS = 60.0
_MAX_TRACKED_CLIENTS = 4096


def _env_bool(name: str, default: bool = False) -> bool:
    raw = str(os.environ.get(name, "") or "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _configured_generation_rpm(settings: Settings) -> int:
    raw = os.environ.get("KB_GENERATION_RATE_LIMIT_PER_MINUTE")
    if raw is not None and str(raw).strip() != "":
        try:
            return max(0, min(10_000, int(str(raw).strip())))
        except ValueError:
            pass
    if bool(getattr(settings, "production", False)):
        return _DEFAULT_PRODUCTION_RPM
    return 0


def _extract_client_ip(request: Request) -> str:
    if _env_bool("KB_TRUST_PROXY_HEADERS", False):
        forwarded = str(request.headers.get("x-forwarded-for") or "").strip()
        if forwarded:
            first = forwarded.split(",", 1)[0].strip()
            if first:
                return first
    client = getattr(request, "client", None)
    host = str(getattr(client, "host", "") or "").strip()
    return host or "unknown"


class SlidingWindowRateLimiter:
    def __init__(
        self,
        *,
        window_seconds: float = _WINDOW_SECONDS,
        max_clients: int = _MAX_TRACKED_CLIENTS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._window_seconds = float(window_seconds)
        self._max_clients = max(16, int(max_clients))
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()

    def check_and_record(self, client_key: str, *, limit: int) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        now = self._clock()
        cutoff = now - self._window_seconds
        key = str(client_key or "unknown").strip().lower() or "unknown"
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is not None:
                while bucket and bucket[0] <= cutoff:
                    bucket.popleft()
                if not bucket:
                    self._buckets.pop(key, None)
                    bucket = None
            if bucket is not None and len(bucket) >= limit:
                self._buckets.move_to_end(key)
                retry_after = max(1, int(math.ceil(self._window_seconds - (now - bucket[0]))))
                return False, retry_after

            if bucket is None:
                while len(self._buckets) >= self._max_clients:
                    oldest_key, oldest_bucket = next(iter(self._buckets.items()))
                    while oldest_bucket and oldest_bucket[0] <= cutoff:
                        oldest_bucket.popleft()
                    self._buckets.pop(oldest_key, None)
                bucket = deque()
                self._buckets[key] = bucket
            else:
                self._buckets.move_to_end(key)

            bucket.append(now)
            return True, 0


GENERATION_RATE_LIMITER = SlidingWindowRateLimiter()


def require_generation_rate_limit(request: Request) -> None:
    settings = auth_settings()
    limit = _configured_generation_rpm(settings)
    if limit <= 0:
        return
    if request_is_authenticated(request, settings=settings) or request_has_management_access(request, settings=settings):
        return
    client_ip = _extract_client_ip(request)
    if client_ip.lower() in _LOOPBACK_HOSTS and not _env_bool("KB_GENERATION_RATE_LIMIT_ENFORCE_LOOPBACK", False):
        return
    allowed, retry_after = GENERATION_RATE_LIMITER.check_and_record(client_ip, limit=limit)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({limit} generation requests per minute). Please retry shortly.",
            headers={"Retry-After": str(retry_after)},
        )
