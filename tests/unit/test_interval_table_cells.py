from __future__ import annotations

import re

import fitz
import pytest

from kb.converter import tables
from kb.converter.interval_table_cells import Glyph, _measurement, interval_tables
from kb.converter.page_table_fallback import inject_table_image_fallbacks
from kb.converter.post_processing import postprocess_markdown
from kb.table_index import table_chunks_from_markdown


def _draw_grid(page, top: int, number: int, fault=""):
    def write(x, y, text, size=10):
        page.insert_text((x, y), text, fontsize=size)

    def center(x, y, text):
        write(x - fitz.get_text_length(text, fontsize=10) / 2, y, text)

    if fault != "no_caption":
        write(35, top-14, f"Table {number}. Measurements per group")
    for y in (top, top+2, top+38, top+108):
        page.draw_line((40, y), (560, y))
    for x, title in [(245, "Control"), (455, "Treated")]:
        if fault == "single_rule" and x == 245:
            continue
        center(x+12 if fault == "off_center" else x, top+13, title)
        page.draw_line((x-94, top+17), (x+94, top+17))
    positions = [190, 300, 400, 510]
    center(94, top+32, "Condition")
    for i, name in enumerate(["Low", "High", "Low", "High"]):
        center(positions[i], top+32, name)
    for j, label in enumerate(["East", "North", "South", "West"]):
        base = top + 52 + 15*j
        write(49, base, label if not (fault == "repeated" and j == 3) else "East")
        for i, x in enumerate(positions):
            if i == 1 and j == 0:
                write(x-18, base, "3.45")
                write(x+3, base-4, "+0.20", size=7)
                if fault != "no_lower":
                    write(x+14 if fault == "wrong_lower" else x+3, base+3, "-0.18", size=7)
            elif i == 2 and j == 1:
                if fault == "shifted":
                    write(x-49, base, "0.25")
                elif fault == "two_numbers":
                    write(x-20, base, "7 8")
                elif fault == "unrelated":
                    write(x-25, base, "Notes follow")
                elif fault == "script":
                    write(x-25, base, "2.8")
                    write(x-5, base-2, "5", size=8)
                else:
                    center(x, base, "< 0.42")
            elif (i, j) != (3, 3):
                center(x, base, f"{10*j+i}.41 ± 0.07")


def test_complete_merged_measurement_table_is_independent_of_generic_finders(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Should not ask an approximate detector to split a proven grid")

    monkeypatch.setattr(tables, "_snapshot_page_tables", unexpected)
    with fitz.open() as doc:
        page = doc.new_page()
        _draw_grid(page, 100, 5)
        data = page.get_text("dict")
        (area, grid), = interval_tables(page, data)
        assert area.number == "5"
        assert grid[0] == ["Condition", "Control / Low", "Control / High", "Treated / Low", "Treated / High"]
        assert grid[1] == ["East", "0.41 ± 0.07", "$3.45^{+0.20}_{-0.18}$", "2.41 ± 0.07", "3.41 ± 0.07"]
        assert grid[2][3] == "< 0.42" and grid[-1][-1] == ""
        (rect, table), = tables._extract_tables_by_layout(page, page_dict=data)
        assert rect.x0 == 40 and rect.y1 == 208
    output = postprocess_markdown("<!-- kb_page: 7 -->\n\nTable 5. Measurements per group\n\n" + table)
    assert "3.45^{+0.20}_{-0.18}" in output
    assert not re.search(r"\$\$", output)
    chunks = table_chunks_from_markdown(output, source_path="measurements.md", schema_version=1)
    rows = [r for r in chunks if r["meta"]["structured_kind"] == "table_row"]
    assert len(rows) == 4 and rows[0]["meta"]["page_start"] == 7
    assert rows[0]["meta"]["table_number"] == 5 and rows[0]["meta"]["table_headers"] == grid[0]


@pytest.mark.parametrize("fault", [
    "no_caption", "single_rule", "off_center", "repeated", "no_lower", "wrong_lower",
    "shifted", "two_numbers", "unrelated", "script",
])
def test_ambiguous_groups_or_values_do_not_produce_verified_rows(fault):
    with fitz.open() as doc:
        page = doc.new_page()
        _draw_grid(page, 100, 5, fault)
        areas = interval_tables(page, page.get_text("dict"))
        assert not any(rows for _, rows in areas)


def test_second_table_image_uses_its_own_rectangle_when_only_the_first_one_is_complete(tmp_path):
    with fitz.open() as doc:
        page = doc.new_page()
        _draw_grid(page, 100, 5)
        _draw_grid(page, 300, 6, "no_lower")
        results = tables._extract_tables_by_layout(page)
        assert len(results) == 1 and results[0][0].y0 == 100
        markdown = "Table 5. Measurements per group\n\n" + results[0][1] + "\n\nTable 6. Measurements per group\n\n"
        params = dict(page=page, page_index=0, pdf_path=tmp_path/"source.pdf", assets_dir=tmp_path, dpi=144)
        out = inject_table_image_fallbacks(markdown, **params)
        assert "![Table 5]" not in out and out.count("![Table 6]") == 1
        assert inject_table_image_fallbacks(out, **params) == out
        saved = fitz.Pixmap(str(tmp_path/"page_1_table_1.png"))
        clip = fitz.Rect(32.2, 296, 567.8, 412)
        assert saved.samples == page.get_pixmap(clip=clip, dpi=144, alpha=False).samples


def test_never_swap_upper_and_lower_limits_due_to_source_draw_order():
    tokens = [Glyph("3", 1, 4, 12, 10, False), Glyph("-", 5, 7, 15, 7, False), Glyph("1", 7, 9, 15, 7, False),
              Glyph("+", 5, 7, 8, 7, False), Glyph("2", 7, 9, 8, 7, False)]
    assert _measurement(tokens, 12, 10) == "$3^{+2}_{-1}$"


def _wrapped_caption(fault: str) -> dict:
    def line(x, y, r, text):
        return {"bbox": (x, y, r, y+10), "spans": [{"text": text}]}

    label = "Table 7." if fault != "statement" else "Table 7. Results are presented below."
    lines = [line(6, 32, 36, label), line(44, 32, 570, "Measured intervals across the samples")]
    lines += [line(6, 32 + i*12, 570, "for each experimental condition") for i in range(1, 13)]
    if fault == "column":
        lines[1] = line(278, 32, 570, "Unrelated text in the second column.")
    if fault == "interruption":
        lines.pop(3)
    if fault == "short":
        lines[4] = line(6, 68, 105, "Last line.")
    if fault == "unrelated":
        lines[-1] = line(6, 176, 455, "Fig. 8. Observed effects.")
    if fault == "narrow":
        lines = [line(l["bbox"][0], l["bbox"][1], min(455, l["bbox"][2]), l["spans"][0]["text"]) for l in lines]
    return {"type": 0, "lines": lines}


@pytest.mark.parametrize("fault", ["", "statement", "column", "interruption", "short", "unrelated", "narrow", "distant"])
def test_detached_label_needs_a_contiguous_paragraph_over_the_actual_frame(fault):
    with fitz.open() as doc:
        page = doc.new_page()
        _draw_grid(page, 260 if fault == "distant" else 200, 7, "no_caption")
        data = page.get_text("dict")
        data["blocks"].insert(0, _wrapped_caption(fault))
        areas = interval_tables(page, data)
        if fault:
            assert not areas
        else:
            (area, grid), = areas
            assert area.number == "7" and len(grid) == 5 and grid[1][2] == "$3.45^{+0.20}_{-0.18}$"
