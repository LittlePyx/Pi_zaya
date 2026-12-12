"""Request-scoped measurements. Store numbers only, never prompts or provider payloads."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Callable

_PHASES = ("retrieval", "rerank", "visual", "generation")
_TOKENS = ("input_token_count", "output_token_count", "total_token_count")


class Phase:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.elapsed = 0.0
        self.started: float | None = None
        self.runs = 0
        self.calls = 0
        self.reported = 0
        self.tokens: dict[str, int] = {}
        self.failures = 0
        self.budget: int | None = None

    def note_budget(self, budget: int | None) -> None:
        with self.lock:
            if type(budget) is int and budget > 0 and self.started is not None:
                self.budget = budget

    def start(self) -> None:
        with self.lock:
            self.started = time.perf_counter()
            self.runs += 1

    def stop(self) -> float:
        with self.lock:
            if self.started is None:
                return 0
            delta = max(0.0, time.perf_counter() - self.started)
            self.elapsed += delta
            self.started = None
            return delta

    def record(self, usage: dict[str, int], *, failed: bool = False) -> None:
        with self.lock:
            if self.started is None:
                return  # a timed-out stream can end after its turn has closed
            self.failures += int(failed)
            self.calls += 1
            exact = {k: usage[k] for k in _TOKENS if type(usage.get(k)) is int and usage[k] >= 0}
            self.reported += int(bool(exact))
            # Never present a partial sum as the cost of all requests.
            self.tokens = {k: self.tokens.get(k, 0) + v for k, v in exact.items()
                           if self.calls == 1 or k in self.tokens}

    def snapshot(self) -> dict:
        with self.lock:
            elapsed = self.elapsed
            if self.started is not None:
                elapsed += max(0.0, time.perf_counter() - self.started)
            return {
                "executed": bool(self.runs),
                "elapsed_ms": round(elapsed * 1000, 2) if self.runs else None,
                "calls": self.calls,
                "failed_calls": self.failures,
                "usage_calls": self.reported,
                **self.tokens,
                **({"thinking_budget": self.budget} if self.budget else {}),
            }


_turn: ContextVar[dict[str, Phase] | None] = ContextVar("turn_phases", default=None)
_active: ContextVar[Phase | None] = ContextVar("active_phase", default=None)


def measured_turn(fn: Callable) -> Callable:
    @wraps(fn)
    def run(*args, **kwargs):
        turn_token = _turn.set({name: Phase() for name in _PHASES})
        active_token = _active.set(None)
        try:
            return fn(*args, **kwargs)
        finally:
            end_phase()
            _active.reset(active_token)
            _turn.reset(turn_token)
    return run


def active_phase() -> Phase | None:
    return _active.get()


def start_phase(name: str) -> None:
    turn = _turn.get()
    if turn:
        end_phase()
        _active.set(turn[name])
        turn[name].start()


def end_phase() -> float:
    phase = _active.get()
    if phase is None:
        return 0.0
    _active.set(None)
    return phase.stop()


@contextmanager
def measure_phase(name: str):
    turn = _turn.get()
    previous = _active.get()
    if not turn or previous is turn[name]:
        yield
        return
    if previous:
        previous.stop()
    phase = turn[name]
    token = _active.set(phase)
    phase.start()
    try:
        yield
    finally:
        phase.stop()
        _active.reset(token)
        if previous:
            previous.start()


def phase_metrics() -> dict:
    turn = _turn.get()
    return {name: phase.snapshot() for name, phase in turn.items()} if turn else {}
