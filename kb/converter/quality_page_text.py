"""Reuse only unmodified, plain page text for one synchronous quality pass."""
from __future__ import annotations

from functools import wraps
import os
from pathlib import Path
import sys
import threading
from typing import Callable, ParamSpec, TypeVar

from kb.pdf_page_access import get_pdf_text

_P = ParamSpec("_P")
_R = TypeVar("_R")
_LOCAL = threading.local()
_MAX_TEXT_BYTES = 8 * 1024 * 1024
_MAX_PAGES = 2048


def _identity(path: Path) -> tuple[int, ...] | None:
    try:
        info = path.stat()
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    except (OSError, ValueError):
        return None


class _PageText:
    def __init__(self, path: Path):
        self.path = path
        self.identity = _identity(path)
        self.pages: dict[int, str] = {}
        self.remaining = _MAX_TEXT_BYTES

    def valid(self) -> bool:
        if self.identity is not None and self.identity == _identity(self.path):
            return True
        # Never reactivate this pass after a file change, even on rollback.
        self.identity = None
        self.pages.clear()
        return False

    def accepts(self, page) -> bool:
        try:
            doc = page.parent
            return (doc.is_pdf and not doc.is_dirty and not doc.needs_pass and not doc.is_repaired
                    and doc.name and Path(doc.name).absolute() == self.path
                    and isinstance(page.number, int) and page.number >= 0 and self.valid())
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            return False


def reuse_quality_text(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Scope reads to an explicit source. Nested calls have separate lifetimes."""
    @wraps(fn)
    def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        previous = getattr(_LOCAL, "source", None)
        source = kwargs.get("source_pdf_path")
        try:
            _LOCAL.source = None
            if isinstance(source, (str, Path)) and source:
                try:
                    _LOCAL.source = _PageText(Path(source).expanduser().absolute())
                except (OSError, RuntimeError, ValueError):
                    pass
            return fn(*args, **kwargs)
        finally:
            _LOCAL.source = previous
    return run


def quality_page_text(page) -> str:
    """Geometry, clipped reads, blocks and images always use their original readers."""
    scope: _PageText | None = getattr(_LOCAL, "source", None)
    if scope is None or not scope.accepts(page):
        return get_pdf_text(page, "text")
    number = page.number
    if number in scope.pages:
        return scope.pages[number]
    value = get_pdf_text(page, "text")
    if (isinstance(value, str) and value and len(scope.pages) < _MAX_PAGES
            and sys.getsizeof(value) <= scope.remaining and scope.valid()):
        scope.pages[number] = value
        scope.remaining -= sys.getsizeof(value)
    return value
