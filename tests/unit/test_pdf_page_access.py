"""PDF text rectangles must not depend on a concurrent table search."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import fitz
import pytest

from kb.pdf_page_access import PAGE_GEOMETRY_LOCK, get_pdf_text, search_pdf_text, table_finder


@pytest.mark.parametrize("initial", [True, False])
@pytest.mark.parametrize("fails", [True, False])
def test_finder_restores_the_callers_height_mode_even_on_aborted_search(initial, fails):
    heights = fitz.TOOLS.set_small_glyph_heights
    saved = heights()

    class Page:
        def find_tables(self, *, strategy):
            assert strategy == "text" and PAGE_GEOMETRY_LOCK.locked()
            heights(not initial)
            if fails:
                raise ValueError("invalid grid")
            return self

    try:
        heights(initial)
        page = Page()
        if fails:
            with pytest.raises(ValueError, match="invalid grid"), table_finder(page, strategy="text"):
                pytest.fail("The native finder should have failed")
        else:
            with table_finder(page, strategy="text") as result:
                assert result is page and PAGE_GEOMETRY_LOCK.locked()
        assert not PAGE_GEOMETRY_LOCK.locked()
        assert bool(heights()) == initial
    finally:
        heights(saved)


@pytest.mark.parametrize("read", [get_pdf_text, search_pdf_text])
def test_another_documents_text_coordinates_wait_until_native_tables_are_detached(read):
    started = Event()
    order = []

    class Page:
        def find_tables(self):
            order.append("find")
            return self

        def get_text(self, kind, *, clip):
            assert PAGE_GEOMETRY_LOCK.locked()
            order.append("read")
            return kind, clip

        search_for = get_text

    def read_other_page():
        started.set()
        return read(Page(), "words", clip=(1, 2, 3, 4))

    with ThreadPoolExecutor(max_workers=1) as pool:
        with table_finder(Page()):
            future = pool.submit(read_other_page)
            assert started.wait(timeout=5)
            order.append("extract")
        assert future.result(timeout=5) == ("words", (1, 2, 3, 4))
    assert order == ["find", "extract", "read"]
