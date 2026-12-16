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
    ("The input-", "to-output ratio", {"input-to-output"}, "The input-to-output ratio"),
    ("The input-", "to-output ratio", {"inputto-output", "input-to-output"}, "The input- to-output ratio"),
    ("The input-", "to-output ratio", {"to-output"}, "The input- to-output ratio"),
    ("The limit is 50-", "100 ms", {"50100"}, "The limit is 50- 100 ms"),
])
def test_rejoin_only_the_attested_same_column_wrap(first, last, forms, expected):
    import fitz

    from kb.converter.page_text_blocks import _join_attested_wraps

    initial = (fitz.Rect(40, 10, 200, 20), first)
    assert _join_attested_wraps([initial, (fitz.Rect(10, 22, 150, 32), last)], frozenset(forms)) == expected
    for box in [(210, 22, 370, 32), (10, 42, 150, 52), (10, 10, 30, 20)]:
        assert _join_attested_wraps([initial, (fitz.Rect(box), last)], frozenset(forms)) == first + " " + last


def test_a_term_printed_as_two_words_in_the_same_paragraph_keeps_its_physical_hyphen():
    import fitz

    from kb.converter.page_text_blocks import _join_attested_wraps
    from kb.pdf_passage_layout import PassageLayout

    lines = [(fitz.Rect(4, 10, 170, 20), "Our signal density matches the signal-"),
             (fitz.Rect(4, 22, 170, 32), "density observations.")]
    quote = _join_attested_wraps(lines, frozenset({"signal", "density"}))
    assert quote == "Our signal density matches the signal-density observations."
    page = "\n".join(s for _, s in lines)
    assert list(PassageLayout().ranges(page, quote, set())) == [(0, len(page))]
    for gap in ("\n\n", " ", " \n", "\n "):
        assert not list(PassageLayout().ranges(page.replace("\n", gap), quote, set()))
    for word in ("signal-densities", "signal density", "signal+ density"):
        assert not list(PassageLayout().ranges(page, quote.replace("signal-density", word), set()))


def test_postprocessing_keeps_a_second_unbroken_compound_and_preserves_code():
    from kb.converter.post_processing import _normalize_common_rendering_artifacts

    sample = "Use scale-independent units.\n\nThese are scale- independent units."
    fixed = _normalize_common_rendering_artifacts(sample)
    assert fixed.count("scale-independent") == 2
    assert "scaleindependent" not in fixed
    ambiguous = sample + "\n\nAn earlier example spells this scaleindependent."
    assert _normalize_common_rendering_artifacts(ambiguous).count("scale-independent") == 1
    code = "\x60\x60\x60\nscale- independent\n\x60\x60\x60"
    assert code in _normalize_common_rendering_artifacts(sample + "\n" + code)
