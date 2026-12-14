"""An appendix and page floats are not citations, even in a numbered reference list."""

from __future__ import annotations

import re

import pytest

from kb.converter import quality_repair
from kb.converter.pipeline import PDFConverter
from kb.converter.post_processing import postprocess_markdown
from kb.converter.post_references import _format_references, _is_post_references_resume_heading_line
from kb.converter.reference_integrity import reference_recovery_regression_reasons


def _entries(first: int, last: int) -> str:
    return "\n".join(f"[{n}] A. Smith. Original sample {n}. Journal of Testing, 2024." for n in range(first, last + 1))


_START = "<!-- kb_page: 7 -->\n\n## References\n\n" + _entries(1, 7)
_NEXT = "\n\n<!-- kb_page: 8 -->\n\n"
_END = "\n\n<!-- kb_page: 9 -->\n\n7. Appendix\n\n## 7.1. Trials\n\nObserved delay was 52 ms."
_IMAGE = "![Figure 3](./assets/a.png)\n\n*Figure 3: Response of the sensor.*"
_TABLE = "| Region | Delay |\n| --- | --- |\n| East | 12 ms |"


@pytest.mark.parametrize("title", ["7. Appendix", "## 7 Appendix A", "IV. Supplementary Material", "8.2 Supplemental Notes"])
def test_bare_numbered_resume_is_not_an_entry(title):
    assert _is_post_references_resume_heading_line(title)
    raw = _START + _NEXT + _entries(8, 10) + _END.replace("7. Appendix", title)
    normalized = _format_references(_format_references(raw))
    assert normalized.count("[7]") == 1
    assert normalized.index("<!-- kb_page: 9 -->") < normalized.index("## " + title.removeprefix("## "))
    assert re.findall(r"kb_page: (\d+)", normalized) == ["7", "8", "9"]


@pytest.mark.parametrize("entry", [
    "[7] Appendix A", "7. Appendix of a study. Journal of Testing, 2023.",
    "7. Supplementary Material for imaging, Nature, 2023.", "7. Appendix. Smith et al.",
])
def test_real_reference_title_does_not_end_the_list(entry):
    assert not _is_post_references_resume_heading_line(entry)


@pytest.mark.parametrize("extra", ["", _IMAGE, _TABLE, "Table S5. Noise measurements at 77 K."])
def test_two_pass_conversion_keeps_floats_and_the_original_numbered_appendix_page(extra):
    raw = _START + _NEXT + extra + "\n\n" + _entries(8, 12) + _END
    for _ in range(2):
        raw = postprocess_markdown(raw)
        parts = re.split(r"<!-- kb_page: (\d+) -->", raw)
        assert parts[1::2] == ["7", "8", "9"]
        page7, page8, page9 = parts[2::2]
        assert "[7] A. Smith" in page7 and "[8] A. Smith" in page8
        assert "## 7. Appendix" in page9 and "52 ms" in page9
        if extra == _IMAGE:
            assert "./assets/a.png" in page8 and "Response of the sensor" in page8
        elif extra == _TABLE:
            assert "East" in page8 and "12 ms" in page8
        elif extra:
            assert "77 K" in page8


def test_sorting_duplicate_or_disordered_reference_numbers_cannot_move_page_markers():
    raw = _START + _NEXT + _entries(9, 10) + "\n<!-- kb_page: 9 -->\n" + _entries(7, 8)
    fixed = _format_references(raw)
    assert fixed.index("<!-- kb_page: 8 -->") < fixed.index("[9]") < fixed.index("<!-- kb_page: 9 -->")
    assert "[8]" in fixed.partition("<!-- kb_page: 9 -->")[2]


def test_moving_a_record_across_an_unchanged_marker_sequence_is_unsafe():
    raw = _START + "\n" + _entries(10, 10) + _NEXT + _entries(8, 9)
    fixed = _format_references(raw)
    assert fixed.index("[10]") < fixed.index("<!-- kb_page: 8 -->") < fixed.index("[8]")
    # A shuffle confined to a single physical page can still be corrected.
    local = _format_references(_START + "\n" + _entries(9, 9) + "\n" + _entries(8, 8))
    assert local.index("[8]") < local.index("[9]")


@pytest.mark.parametrize("suffix", [
    "\n## 7. Appendix\n\n## 7.1. Trials", "\n## Supplementary Material\n\n## 1. Methods",
    _NEXT + "## 2. Results", "\n## 2. Results" + _NEXT + "Later page",
])
def test_early_references_may_not_move_past_appendices_or_page_boundaries(suffix):
    raw = _START + suffix
    assert quality_repair._move_early_references_to_end(raw) == (raw, False)
    fixed = postprocess_markdown(raw)
    assert fixed.index("## References") < fixed.index("## ", fixed.index("[7]"))


@pytest.mark.parametrize("extra", [_IMAGE, _TABLE, "Figure 1. Test signal.", "## 8. Results"])
def test_recovery_cannot_move_objects_even_if_all_markers_and_links_survive(extra):
    before = _START + _NEXT + extra + _END
    moved = _START + _NEXT + _END + "\n\n" + extra
    assert reference_recovery_regression_reasons(before, moved)
    assert not reference_recovery_regression_reasons(before, before)


@pytest.mark.parametrize("extra", ["", _IMAGE, _TABLE])
def test_late_quality_repair_rejects_recovered_text_that_would_drop_a_page_or_figure(tmp_path, monkeypatch, extra):
    before = _START + _NEXT + extra + "\n\n" + _entries(8, 9) + _END
    recovered = "## References\n" + _entries(1, 7) + (_NEXT if extra else "\n") + _entries(8, 12)
    monkeypatch.setattr(quality_repair, "_extract_pdf_reference_markdown", lambda _: (recovered, 12))
    monkeypatch.setattr(quality_repair, "_extract_cached_reference_markdown", lambda _: ("", 0))
    fixed, changed = quality_repair._backfill_references_from_pdf_text(before, tmp_path / "sample.md", "sample.pdf")
    assert not changed and fixed == before
    # Sanity control: a safe additional reference page is accepted by both paths.
    original = _START + _END
    safe = "## References\n" + _entries(1, 7) + _NEXT + _entries(8, 12)
    monkeypatch.setattr(quality_repair, "_extract_pdf_reference_markdown", lambda _: (safe, 12))
    clean, changed = quality_repair._backfill_references_from_pdf_text(original, tmp_path / "sample.md", "sample.pdf")
    assert changed and "[12]" in clean and clean.endswith(_END.strip())
    early = PDFConverter._replace_or_append_references_section(original, safe, force_replace=True)
    assert "[12]" in early and early.endswith(_END.strip())
    assert not reference_recovery_regression_reasons(original, early)
