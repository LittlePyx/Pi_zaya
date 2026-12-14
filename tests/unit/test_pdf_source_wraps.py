from __future__ import annotations

import pytest


def test_header_scan_reuses_its_source_pages_and_never_combines_spelling_across_documents():
    from kb.converter.layout_analysis import build_repeated_noise_texts, scan_document_lines

    class Page:
        calls = 0

        def get_text(self, kind):
            assert kind == "text"
            self.calls += 1
            return "Repeated label\nAn OpticalNet example, well-known.\nA split inter-\nval"

    pages = [Page() for _ in range(50)]
    noise, spellings = scan_document_lines(pages)
    assert sum(p.calls for p in pages) == 11 and max(p.calls for p in pages) == 1
    assert isinstance(spellings, frozenset)
    assert "OpticalNet" in spellings and "well-known" in spellings
    assert not spellings.intersection({"interval", "wellknown", "inter"})
    assert "Repeated label" in noise and build_repeated_noise_texts(pages) == noise
    assert scan_document_lines([]) == (set(), frozenset())


@pytest.mark.parametrize(("first", "last", "forms", "expected"), [
    ("From Opti-", "calNet", {"OpticalNet"}, "From OpticalNet"),
    ("An inter-", "val varies.", {"interval"}, "An interval varies."),
    ("An inter-", "val varies.", {"Interval"}, "An inter- val varies."),
    ("An inter-", "val varies.", {"interval", "inter-val"}, "An inter- val varies."),
    ("We re-", "signed", {"resigned"}, "We re- signed"),
    ("From x/Opti-", "calNet", {"OpticalNet"}, "From x/Opti- calNet"),
    ("Opti-", "calNet-v2", {"OpticalNet"}, "Opti- calNet-v2"),
    ("low-", "level", {"low-level"}, "low- level"),
    ("The limit is 50-", "100 ms", {"50100"}, "The limit is 50- 100 ms"),
])
def test_rejoin_only_the_attested_same_column_wrap(first, last, forms, expected):
    import fitz

    from kb.converter.page_text_blocks import _join_attested_wraps

    initial = (fitz.Rect(40, 10, 200, 20), first)
    assert _join_attested_wraps([initial, (fitz.Rect(10, 22, 150, 32), last)], frozenset(forms)) == expected
    for box in [(210, 22, 370, 32), (10, 42, 150, 52), (10, 10, 30, 20)]:
        assert _join_attested_wraps([initial, (fitz.Rect(box), last)], frozenset(forms)) == first + " " + last
