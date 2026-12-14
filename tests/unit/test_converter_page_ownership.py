"""Regression checks for parallel local extraction and final pages with a bibliography."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest

from kb.converter import tables
from kb.converter.abstract_headings import insert_abstract_heading_only
from kb.converter.config import ConvertConfig
from kb.converter.page_table_fallback import detect_table_rects_for_fallback
from kb.converter.pipeline import PDFConverter
from kb.converter.post_processing import postprocess_markdown
from kb.converter.reference_markdown import has_body_before_references, restore_mixed_reference_tail


_PROSE = ("In this study we report the observed changes in the measured signal and compare "
          "them with the expected response of the original instrument. " * 2).strip()


@pytest.mark.parametrize("marker", ["<!-- kb_page: 5 -->", "<!-- KB_PAGE: 0003 -->"])
def test_partial_page_prose_and_captions_are_not_an_abstract(marker):
    for line in (_PROSE, "**Table 1.** " + _PROSE, "Abstractification is an unrelated word."):
        md = f"{marker}\n\n# Optical system\n\n{line}"
        assert insert_abstract_heading_only(md) == (md, False)
        assert "# Abstract" not in postprocess_markdown(md)


@pytest.mark.parametrize("prefix", ["**Table 1.**", "**Fig. S2:**", "Figure 3:", "Table II."])
def test_first_page_caption_cannot_seed_abstract_or_move_it_to_page_two(prefix):
    md = f"<!-- kb_page: 1 -->\n\n# Optical system\n\n{prefix} {_PROSE}\n\n<!-- kb_page: 2 -->\n\n{_PROSE}"
    assert insert_abstract_heading_only(md) == (md, False)
    assert "# Abstract" not in postprocess_markdown(md)


def test_real_opening_prose_still_recovers_the_abstract_without_changing_the_second_page():
    tail = "<!-- kb_page: 2 -->\n\nAbstract data types constrain the format."
    md = f"<!-- kb_page: 1 -->\n\n# Optical system\n\n{_PROSE}\n\n{tail}"
    fixed, changed = insert_abstract_heading_only(md)
    assert changed and fixed.count("## Abstract") == 1 and fixed.endswith(tail)
    assert fixed.index("## Abstract") < fixed.index(_PROSE)
    assert insert_abstract_heading_only(fixed) == (fixed, False)


def test_finder_cells_and_screenshot_fallback_share_one_critical_section(tmp_path):
    calls = []
    lock = tables._PYMUPDF_TABLE_FINDER_LOCK

    # A new native find resets the shared characters at every call. A second
    # page may own another document and still overwrite the first page's cells.
    class NativePage:
        rect = fitz.Rect(0, 0, 400, 500)

        def find_tables(self, **_):
            calls.append(("find", lock.locked()))
            return SimpleNamespace(tables=[SimpleNamespace(bbox=(20, 60, 360, 200), extract=self.extract)])

        def extract(self):
            calls.append(("read", lock.locked()))
            return [["Run", "Value"], ["North", "0.12"], ["West", "0.14"]]

    page = NativePage()
    snapshot, = tables._snapshot_page_tables(page, {}, page_w=400, page_h=500)
    assert snapshot[1][1] == ["North", "0.12"]
    assert detect_table_rects_for_fallback(page, page_index=0, pdf_path=tmp_path / "sample.pdf")
    assert calls == [("find", True), ("read", True), ("find", True)]
    assert not lock.locked()


@pytest.mark.parametrize(("prefix", "expected"), [
    ("Page 17 of 21\nOptics Letters", False),
    ("ACM Trans. Graph., Vol. 15, No. 3\n12", False),
    ("Table 5: Lens parameters", True),
    ("The difference was 0.32%.", True),
    ("经校准后的测量结果为 8 毫秒。", True),
])
def test_only_reference_pages_without_original_body_text_can_skip_rendering(prefix, expected):
    assert has_body_before_references(prefix + "\nReferences\n[1] A. Smith. A study, 2023.") is expected
    assert not has_body_before_references("A reference in a sentence.\n[2] B. Smith, 2024.")


_BODY = "<!-- kb_page: 8 -->\n\nThe delay was 12 ms.\n\n| Method | Delay |\n| --- | --- |\n| N | 12 |"
_LIST = ("[1] Ada Smith, Bob Grant, and Carl Wood. 2022. Learning to estimate the movement of the "
         "surface from images of the ocean at night in the absence of direct observations. In Proceedings "
         "of the Ocean Conference. 211–245.\n[2] James Wilson. 2018. An atlas of the sky. Stellar Review.")


def test_preserve_a_mixed_page_and_title_after_the_year_on_both_cleanup_passes():
    raw = "The delay was 12 ms.\nReferences\n" + _LIST
    rendered = _BODY + "\n\n# R EFERENCES\n\n" + _LIST.replace("\n", " ")
    restored = restore_mixed_reference_tail(rendered, raw)
    assert restored == _BODY + "\n\n# References\n\n" + _LIST
    cleaned = postprocess_markdown(postprocess_markdown(restored))
    assert cleaned.count("<!-- kb_page: 8 -->") == 1
    assert cleaned.index("12 ms") < cleaned.index("References") < cleaned.index("[1]") < cleaned.index("[2]")
    assert "absence of direct observations" in cleaned and "Ocean Conference" in cleaned
    assert "An atlas of the sky" in cleaned


def test_boundary_audit_uses_physical_page_and_excludes_shared_sequences():
    from tools.research_qa.audit_reference_boundaries import measure

    raw = "Power is 200 milli-\nwatts per device.\nReferences\nPower is 200 milliwatts at rest."
    page = "<!-- kb_page: 7 -->\n\nPower is 200 milliwatts at rest."
    score = measure(raw, page, 7)
    assert score["before"] == 2 and score["kept_before"] == 0
    assert score["after"] == score["kept_after"] == 2
    with pytest.raises(ValueError, match="marker"):
        measure(raw, page, 6)
    with pytest.raises(ValueError, match="marker"):
        measure(raw, page + page, 7)


@pytest.mark.parametrize("extra", [
    "\n<!-- kb_page: 9 -->", "\n# Appendix", "\nAn image ![raw](plot.png)",
    "\n| Region | Intensity |", "\n## References", "\n~~~",
])
def test_a_second_boundary_or_a_structured_object_blocks_reference_tail_replacement(extra):
    raw = "Results.\nReferences\n" + _LIST
    md = _BODY + "\n\n# References\n" + _LIST.replace("\n", " ") + extra
    assert restore_mixed_reference_tail(md, raw) == md


def test_same_number_does_not_justify_replacing_a_different_record():
    md = _BODY + "\n\n# References\n" + _LIST.replace("\n", " ")
    raw = "Results.\nReferences\n" + _LIST.replace("Ada Smith", "J. Avery")
    assert restore_mixed_reference_tail(md, raw) == md


def test_unnumbered_author_lines_require_the_same_records_in_the_same_order():
    a = "Jane Wilson, Arun Gupta, and Ada Brown. Distant stars. Journal of Science, 2021."
    b = "Ada Brown, Arun Gupta, and Jane Wilson. Solar flares. Journal of Science, 2020."
    raw = f"Final paragraph.\nReferences\n{a}\n{b}"
    md = f"{_BODY}\n\n## References\n{a} {b}"
    assert restore_mixed_reference_tail(md, raw).endswith(a + "\n" + b)
    assert restore_mixed_reference_tail(md, raw.replace("Solar flares", "A different study")) == md
    assert restore_mixed_reference_tail(md, raw.replace(a + "\n" + b, b + "\n" + a)) == md
    partial = "\nAda Brown, Arun Gupta, and Jane Wilson. Continued on the next"
    assert restore_mixed_reference_tail(md + partial, raw + partial) == md + partial


def test_a_split_unit_cannot_earn_an_extra_column():
    score = tables._markdown_table_quality_score
    intact = "| Name | Time (ms) |\n| --- | --- |\n| A | 12 |"
    broken = "| Name | Time (m | s) |\n| --- | --- | --- |\n| A | 12 |  |"
    distinct = "| Name | Time (ms) | Gain (%) |\n| --- | --- | --- |\n| A | 12 | 75 |"
    assert score(broken) < score(intact) < score(distinct)


def _measurement_pdf(path: Path) -> None:
    # The adjacent pages reuse the same cell coordinates but have different
    # numbers. The second page also starts a reference section below the grid.
    with fitz.open() as doc:
        for n in range(2):
            page = doc.new_page(width=440, height=650)
            page.insert_text((45, 60), f"Table {n + 1}: Timing estimates for trial {n + 1}", fontsize=12)
            for x in (45, 175, 290, 390):
                page.draw_line((x, 82), (x, 182))
            for y in range(82, 183, 25):
                page.draw_line((45, y), (390, y))
            rows = [
                ["Device", "Rate (Hz)", "Delay (ms)"],
                ["Amber", str(105 + n), str(32 + n)],
                ["Jade", "235", "42"],
                ["Teal", "398", "31"],
            ]
            for k, row in enumerate(rows):
                for x, word in zip((52, 182, 297), row):
                    page.insert_text((x, 99 + 25 * k), word)
            page.insert_text((45, 248), f"The observed response had a delay of {32 + n} ms in trial {n + 1}.")
            if n:
                page.insert_text((45, 295), "References", fontsize=14)
                page.insert_text((45, 328), "[1] A. Smith. A real time measurement. Applied Science, 2025.", fontsize=10)
        doc.save(path)


def test_parallel_tables_keep_page_coordinates_units_body_and_references(tmp_path):
    pdf = tmp_path / "meter.pdf"
    _measurement_pdf(pdf)
    cfg = ConvertConfig(
        pdf_path=pdf, out_dir=tmp_path, translate_zh=False, start_page=0, end_page=-1,
        skip_existing=False, keep_debug=False, llm=None, speed_mode="no_llm",
    )
    PDFConverter(cfg).convert(str(pdf), str(tmp_path))
    md = (tmp_path / "output.md").read_text(encoding="utf-8")
    assert md.count("<!-- kb_page:") == 2 and md.startswith("<!-- kb_page: 1 -->")
    one, two = md.split("<!-- kb_page: 2 -->")
    for n, (page, other) in enumerate(((one, two), (two, one))):
        row = f"| Amber | {105 + n} | {32 + n} |"
        assert page.count(row) == 1 and row not in other
        assert "| Device | Rate (Hz) | Delay (ms) |" in page
        assert f"delay of {32 + n} ms in trial {n + 1}" in page
    assert two.index("Amber") < two.index("References") < two.index("A. Smith")
