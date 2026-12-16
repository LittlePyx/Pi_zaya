from __future__ import annotations

from dataclasses import replace

import fitz
import pytest

from kb.converter import tables
from kb.converter.estimate_tables import _correct, estimate_frames, estimate_tables
from kb.converter.interval_table_cells import _segments
from kb.converter.printed_math_signs import _shape
from kb.table_index import table_chunks_from_markdown


def _draw(doc, fault=""):
    page = doc.new_page()
    caption = "Table II. Values with upper and lower errors"
    right = 40 + fitz.get_text_length(caption, fontsize=10)
    page.insert_text((40, 90 if fault != "distant" else 45), caption, fontsize=10)
    for y in [100, 102, 121, 202, 204]:
        if fault != "bottom" or y != 204:
            page.draw_line((40, y), (right, y))
    if fault != "header":
        page.insert_text((40, 115), "Measurement", fontsize=9)
    if fault == "two_headers":
        page.insert_text((right-40, 115), "Group A", fontsize=9)
    start = right - fitz.get_text_length("+0.20", fontsize=7)
    for i, label in enumerate(["Earth", "Mars", "Venus", "Saturn", "Fraction"]):
        y = 136 + i * 15
        page.insert_text((40, y), "Earth" if i == 2 and fault == "repeated" else label, fontsize=10)
        if i == 4:
            page.insert_text((right - fitz.get_text_length("2.15%", fontsize=10), y), "2.15%", fontsize=10)
            continue
        value = "-0.62" if i == 2 else "3.45"
        page.insert_text((start - fitz.get_text_length(value, fontsize=10) - .4, y), value, fontsize=10)
        page.insert_text((start, y - 4), "+0.20", fontsize=7)
        if not (fault == "no_lower" and i == 1):
            x = start + (2.2 if fault == "shifted" and i == 1 else 0)
            page.insert_text((x, y + 3), "-0.18", fontsize=7)
    return page


def test_double_rules_and_empty_second_header_do_not_consume_data():
    with fitz.open() as doc:
        page = _draw(doc)
        data = page.get_text("dict")
        (frame, rows), = estimate_tables(page, data)
        assert frame.number == "II"
        assert rows[0] == ["Measurement", ""]
        assert rows[1] == ["Earth", "$3.45^{+0.20}_{-0.18}$"]
        assert rows[3] == ["Venus", "$-0.62^{+0.20}_{-0.18}$"]
        assert rows[5] == ["Fraction", "2.15%"]
        (_, grid), = tables._extract_tables_by_layout(page, page_dict=data)
    assert grid.startswith("| Measurement |  |\n| --- | --- |\n| Earth |")
    assert len(grid.splitlines()) == 7
    text = "<!-- kb_page: 3 -->\n\n**Table II.** See Table 8 for calibration.\n\n" + grid
    entries = table_chunks_from_markdown(text, source_path="measure.md", schema_version=1)
    indexed = [r["meta"] for r in entries if r["meta"]["structured_kind"] == "table_row"]
    assert len(indexed) == 5 and indexed[0]["table_row_label"] == "Earth"
    assert all(r["table_caption"].startswith("Table II.") and r["page_start"] == 3
               and r["table_number"] == 0 for r in indexed)


@pytest.mark.parametrize("fault", ["bottom", "header", "two_headers", "distant"])
def test_incomplete_frame_cannot_claim_a_grid(fault):
    with fitz.open() as doc:
        page = _draw(doc, fault)
        assert not estimate_frames(page, page.get_text("dict"))


@pytest.mark.parametrize("fault", ["no_lower", "repeated", "shifted"])
def test_missing_or_misregistered_glyphs_retain_only_the_frame(fault):
    with fitz.open() as doc:
        page = _draw(doc, fault)
        (frame, rows), = estimate_tables(page, page.get_text("dict"))
        assert frame.number == "II" and not rows


def test_text_encoding_cannot_override_actual_ink():
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((80, 100), "+=-", fontsize=13)
        line = page.get_text("rawdict")["blocks"][0]["lines"][0]
        plus, equal, minus = next(_segments(line, []))
        broken = replace(plus, value="þ")
        assert _correct(page, [broken], {"þ": "+"}) == [plus]
        assert _correct(page, [broken], {}) == [broken]
        with pytest.raises(ValueError, match="Multiple"):
            _correct(None, [broken, broken], {"þ": "+"})
        for glyph in [equal, replace(minus, value="þ"), replace(equal, value="þ")]:
            with pytest.raises(ValueError, match="operator"):
                _correct(page, [glyph], {"þ": "+", "=": "/"})


def test_cross_slash_and_clipped_or_extra_ink():
    def detect(predicate):
        pixels = bytes(0 if predicate(x, y) else 255 for y in range(45) for x in range(31))
        return _shape(pixels, 31, 45)

    assert detect(lambda x, y: 3 <= x <= 27 and 10 <= y <= 34 and (x == 15 or y == 22)) == "+"
    assert detect(lambda x, y: abs(x - 23 + y / 3) < 1) == "/"
    assert not detect(lambda x, y: abs(x - 6 - y / 3) < 1)
    assert not detect(lambda x, y: 5 < x < 22 and y in (14, 24))
    assert not detect(lambda x, y: x == 15 or y == 22)
    assert not detect(lambda x, y: x == 15 or y in (15, 22))
    assert not _shape(b"", 31, 45)


def test_original_parameter_row_selects_two_separate_cells_including_both_error_signs():
    from kb.pdf_passage_geometry import passage_geometry

    quote = "| Venus | $-0.62^{+0.20}_{-0.18}$ |"
    with fitz.open() as doc:
        page = _draw(doc)
        kind, boxes = passage_geometry(page, quote)
        assert kind == "passage" and len(boxes) == 2
        assert boxes[0]["x"] + boxes[0]["w"] < boxes[1]["x"]
        selected = []
        for run in page.get_texttrace():
            for code, _, _, (x, y, r, b) in run["chars"]:
                cx, cy = (x+r) / 2 / page.rect.width, (y+b) / 2 / page.rect.height
                if any(a["x"] <= cx <= a["x"]+a["w"] and a["y"] <= cy <= a["y"]+a["h"] for a in boxes):
                    selected.append(chr(code))
        assert "".join(selected) == "Venus-0.62+0.20-0.18"
        for error in [quote.replace("Venus", "Mars"), quote.replace("-0.62", "0.62"),
                      quote.replace("+0.20", "+0.02"), quote.replace("_{-0.18}", "")]:
            assert passage_geometry(page, error) == ("none", [])
        assert passage_geometry(page, "| Fraction | 2.15% |")[0] == "passage"
        assert passage_geometry(page, "| Fraction | 2.51% |") == ("none", [])
        page = _draw(doc, "no_lower")
        assert passage_geometry(page, quote) == ("none", [])
