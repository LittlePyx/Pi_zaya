"""Coordinate PDF text geometry with PyMuPDF's process-wide table state."""
from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import Any, Iterator


# find_tables swaps both the global cell buffer and the text height mode.
# Separate Documents per page do not isolate either of those two resources.
PAGE_GEOMETRY_LOCK = threading.Lock()


def get_pdf_text(page: Any, *args: Any, **kwargs: Any) -> Any:
    """Detach the text and its coordinates before a finder changes glyph heights."""
    with PAGE_GEOMETRY_LOCK:
        return page.get_text(*args, **kwargs)


def search_pdf_text(page: Any, *args: Any, **kwargs: Any) -> Any:
    with PAGE_GEOMETRY_LOCK:
        return page.search_for(*args, **kwargs)


@contextmanager
def table_finder(page: Any, **kwargs: Any) -> Iterator[Any]:
    """Keep the cell snapshot under the lock, including calls to Table.extract()."""
    import fitz

    with PAGE_GEOMETRY_LOCK:
        # PyMuPDF normally restores this switch, but a failed find can leave
        # it enabled. Preserve a caller's pre-existing mode on either path.
        heights = getattr(getattr(fitz, "TOOLS", None), "set_small_glyph_heights", None)
        previous = bool(heights()) if heights else None
        try:
            yield page.find_tables(**kwargs)
        finally:
            if heights and bool(heights()) != previous:
                heights(previous)
