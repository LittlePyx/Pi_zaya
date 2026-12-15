from __future__ import annotations

import fitz
import pytest

from kb.converter.pdf_column_order import column_swap, restore_column
from kb.converter.quality_repair import (
    _recover_corrupted_source_pages_from_pdf_text,
    _source_page_coverage_quality,
)


def _paragraph(word):
    return "\n".join(" ".join(f"{word}{4 * i + j:03d}" for j in range(4)) for i in range(22)) + "."


@pytest.fixture
def columns(tmp_path):
    pdf = tmp_path / "columns.pdf"
    left, right = _paragraph("analytical"), _paragraph("Comparison")
    with fitz.open() as doc:
        page = doc.new_page(width=612, height=792)
        for x, text in ((52, left), (315, right)):
            page.insert_text((x, 64), text, fontsize=9)
        doc.save(pdf)
        blocks = page.get_text("blocks", sort=True)
    return pdf, left.replace("\n", " "), right.replace("\n", " "), blocks


@pytest.mark.parametrize("split", [False, True])
def test_repair_requires_both_complete_columns_and_preserves_page_and_figure(columns, split):
    pdf, left, right, _ = columns
    *first, rest = right.split(" ", 20)
    prefix = "<!-- kb_page: 1 -->\n\n"
    tail = "\n\n![Figure 1](./assets/chart.png)\n\n**Figure 1.** Panel detail.\n\n101102-1\n"
    if split:
        body = " ".join(first) + " " + left + "\n\n" + rest
        expected = left + "\n\n" + " ".join(first) + "\n\n" + rest
    else:
        body = right + " " + left
        expected = left + "\n\n" + right
    md = prefix + body + tail
    health = _source_page_coverage_quality(md, pdf)
    assert health["evidence_unreliable_pages"] == [1]
    assert health["source_page_text_corruption_pages"][0]["reason"] == "reversed_prose_columns"
    assert "reversed_prose_columns" in health["page_evidence_profiles"][0]["reason_codes"]
    fixed, changed = _recover_corrupted_source_pages_from_pdf_text(md, pdf.with_suffix(".md"), pdf)
    assert changed and fixed == prefix + expected + tail
    assert _source_page_coverage_quality(fixed, pdf)["evidence_unreliable_pages"] == []
    assert _recover_corrupted_source_pages_from_pdf_text(fixed, pdf.with_suffix(".md"), pdf) == (fixed, False)


def test_no_swap_for_edited_missing_or_ambiguous_text_and_unrelated_geometry(columns):
    _, left, right, blocks = columns
    raw = right + " " + left
    for segment in (raw.replace("055", "056", 1), raw.replace("043", "-043", 1),
                    raw[:-1], raw + left, raw + " " + right, left + " " + right,
                    raw.replace("analytical024", "**analytical024**"), "    " + raw):
        assert column_swap(segment, blocks, 612) is None
    for layout in (blocks[:1], blocks * 2, [*blocks, (3, 80, 25, 133, "Side note")],
                   [blocks[0], (315, 61, 570, 380, right)]):
        assert column_swap(raw, layout, 612) is None


@pytest.mark.parametrize("wrapper", [
    "~~~text\n{}\n~~~", "$$\n{}\n$$", "## References\n{}", "<!-- kb_page: 1 -->\n{}", "Body {}",
])
def test_protected_and_ambiguous_markers_are_never_reordered(columns, wrapper):
    pdf, left, right, _ = columns
    md = wrapper.format(f"<!-- kb_page: 1 -->\n\n{right} {left}")
    assert not _source_page_coverage_quality(md, pdf)["source_page_text_corruption_pages"]


def test_offsets_preserve_original_ligatures_and_math_spelling(columns):
    _, left, right, blocks = columns
    left = left.replace("analytical", "eﬃcient")
    right = right.replace("Comparison", "Result ≈ ")
    raw = right.replace("≈", r"\approx") + " " + left.replace("ﬃ", "ffi")
    spans = column_swap(raw, [(*blocks[0][:4], left), (*blocks[1][:4], right)], 612)
    assert spans
    assert restore_column(raw, spans) == left.replace("ﬃ", "ffi") + "\n\n" + right.replace("≈", r"\approx")
