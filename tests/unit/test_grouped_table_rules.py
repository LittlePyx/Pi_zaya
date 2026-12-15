from __future__ import annotations

from types import SimpleNamespace

import fitz
import pytest

from kb.converter.table_source_lines import simple_ruled_tables
from kb.converter.tables import _table_rows_to_markdown
from kb.table_index import table_chunks_from_markdown


def _line(x, y, value):
    return {"bbox": (x - 12, y - 7, x + 12, y + 2),
            "spans": [{"text": value, "origin": (x - 12, y), "size": 9}]}


def _source():
    draw = [{"type": "s", "rect": fitz.Rect(100, y, 440, y)} for y in (100, 115, 130, 180)]
    draw += [{"type": "s", "rect": fitz.Rect(x, 100, x, 180)} for x in (100, 160, 300, 440)]
    page = SimpleNamespace(rotation=0, get_drawings=lambda: draw)
    lines = [_line(x, 110, title) for x, title in zip((130, 230, 370), ("Time", "1 h", "4 h"))]
    for y, values in [
        (125, ("Batch", "p", "Rate", "p", "Rate")),
        (143, ("One", "0.35", "10", "< $10^{-5}$", "22")),
        (158, ("Two", "2 × $10^{-4}$", "14", "0.21", "−1")),
        (173, ("Three", "0.61", "15", "0.42", "6")),
    ]:
        lines.extend(_line(x, y, v) for x, v in zip((130, 195, 265, 335, 405), values))
    lines.append(_line(123, 193, "Table 3 | Measured performance"))
    return page, lines


def _extract(page, lines):
    return simple_ruled_tables(page, {"blocks": [{"lines": lines}]}, include_groups=True)


def test_vertical_rules_and_repeated_headers_separate_values_in_the_index():
    page, lines = _source()
    page.get_drawings().append({"type": "s", "rect": fitz.Rect(300.3, 100, 300.3, 130)})
    (box, grid), = _extract(page, lines)
    assert box == (100, 100, 440, 180)
    assert grid[0] == ["Time / Batch", "1 h / p", "1 h / Rate", "4 h / p", "4 h / Rate"]
    assert grid[1] == ["One", "0.35", "10", "< $10^{-5}$", "22"]
    md = "<!-- kb_page: 2 -->\n\n" + _table_rows_to_markdown(grid) + "\n\n**Table 3.** Measured performance."
    rows = [c for c in table_chunks_from_markdown(md, source_path="paper.md", schema_version=1)
            if c["meta"]["structured_kind"] == "table_row"]
    assert len(rows) == 3
    assert all(c["meta"]["page_start"] == 2 and c["meta"]["table_number"] == 3 for c in rows)
    assert "4 h / p = < $10^{-5}$" in rows[0]["text"]
    assert "1 h / p = 2 × $10^{-4}$" in rows[1]["text"]
    assert "4 h / Rate = −1" in rows[1]["text"]


@pytest.mark.parametrize("defect", [
    "absent", "short_rule", "no_caption", "duplicate", "drift", "reordered", "prose", "crossing",
    "moved_parent", "no_origin", "extra", "rotated", "ambiguous_power", "delimiter",
])
def test_grouped_grids_require_complete_independent_evidence(defect):
    page, lines = _source()
    if defect == "absent":
        lines.pop(12)
    elif defect == "short_rule":
        page.get_drawings()[6]["rect"].y1 = 152
    elif defect == "no_caption":
        lines.pop()
    elif defect == "duplicate":
        lines[8]["spans"][0]["text"] = "Two"
    elif defect == "drift":
        lines[9] = _line(205, 143, "0.7")
    elif defect == "reordered":
        lines[6]["spans"][0]["text"] = "Rate"
    elif defect == "prose":
        lines[12]["spans"][0]["text"] = "see Fig. 4"
    elif defect == "crossing":
        lines[12] = _line(437, 143, "22")
    elif defect == "moved_parent":
        lines[1] = _line(195, 110, "1 h")
    elif defect == "no_origin":
        lines[10]["spans"][0].pop("origin")
    elif defect == "extra":
        lines.append(_line(231, 173, "1"))
    elif defect == "rotated":
        page.rotation = 90
    elif defect == "ambiguous_power":
        lines[11]["spans"][0]["text"] = "< 10−5"
    elif defect == "delimiter":
        lines[1]["spans"][0]["text"] = "Left | Right"
    assert not _extract(page, lines)
