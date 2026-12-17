"""Source geometry checks for tables whose captions and prose share the same PDF block."""

from __future__ import annotations

from types import SimpleNamespace

import fitz
import pytest

from kb.converter import tables
from kb.converter.post_processing import postprocess_markdown
from kb.converter.table_source_lines import simple_ruled_tables, swallows_prose


def _line(x, y, text, width=48):
    return {"bbox": (x, y - 4, x + width, y + 4), "spans": [{"text": text}]}


def _page(rules=(70, 84, 124), *, rotation=0):
    drawings = [{"rect": fitz.Rect(80, y, 340, y)} for y in rules]
    return SimpleNamespace(rect=fitz.Rect(0, 0, 420, 600), get_drawings=lambda: drawings,
                           rotation=rotation, has_table_hint=True)


def _example():
    lines = [
        _line(90, 77, "Domain"), _line(200, 77, "Measurement"),
        _line(90, 91, "East"), _line(200, 91, "11.74 ms"),
        _line(90, 103, "West"), _line(200, 103, "10.07 ms"),
        _line(200, 115, "< 2 ms error"), _line(38, 132, "Table 4: Instrument response", 320),
        _line(38, 147, "The training data contained records from three years.", 332),
        _line(38, 160, "The testing data contained only recent results.", 332),
    ]
    return {"blocks": [{"lines": lines}]}


def test_rectified_cells_keep_their_header_units_and_multiline_data_with_a_blank_label():
    (rect, rows), = simple_ruled_tables(_page(), _example())
    assert tuple(rect) == (80, 70, 340, 124)
    assert rows == [["Domain", "Measurement"], ["East", "11.74 ms"], ["West", "10.07 ms"], ["", "< 2 ms error"]]


def _open_grid():
    source = _example()
    lines = source["blocks"][0]["lines"]
    lines.insert(6, _line(90, 115, "South"))
    page = _page((84, 122))
    drawings = page.get_drawings()
    for y0, y1 in ((70, 84), (84, 97), (97, 109), (109, 122)):
        drawings.append({"type": "s", "rect": fitz.Rect(170, y0, 170, y1)})
    return page, source


def test_open_top_table_keeps_all_raised_signs_with_their_own_measurement():
    page, data = _open_grid()
    line = data["blocks"][0]["lines"][5]
    pieces = ["2 × 10", "−", "4", "/1 × 10", "−", "6"]
    spans = []
    for i, piece in enumerate(pieces):
        x = 200 + i * 8
        y, size = (106, 10) if i in {0, 3} else (102, 7)
        spans.append({"text": piece, "origin": (x, y), "bbox": (x, y - size, x + 8, y), "size": size})
    line["spans"] = spans
    (box, rows), = simple_ruled_tables(page, data)
    assert box == (80, 70, 340, 122)
    assert rows[1] == ["East", "11.74 ms"]
    assert rows[2] == ["West", "2 × $10^{-4}$/1 × $10^{-6}$"]
    assert rows[3] == ["South", "< 2 ms error"]


@pytest.mark.parametrize("fault", [
    "no_header", "gap", "continuous", "duplicate", "misaligned", "wrong_column",
    "missing_label", "wrong_row", "misplaced_header", "no_caption", "extra_column",
])
def test_two_horizontal_rules_require_complete_and_aligned_column_separators(fault):
    page, data = _open_grid()
    drawings = page.get_drawings()
    lines = data["blocks"][0]["lines"]
    if fault == "no_header":
        drawings.pop(2)
    elif fault == "gap":
        drawings.pop(3)
    elif fault == "continuous":
        drawings[2:] = [{"type": "s", "rect": fitz.Rect(170, 70, 170, 122)}]
    elif fault == "duplicate":
        drawings.append(drawings[-1])
    elif fault == "misaligned":
        drawings[-1]["rect"] = fitz.Rect(179, 109, 179, 122)
    elif fault == "wrong_column":
        for d in drawings[2:]:
            r = d["rect"]
            d["rect"] = fitz.Rect(225, r.y0, 225, r.y1)
    elif fault == "missing_label":
        lines.pop(6)
    elif fault == "wrong_row":
        lines[4:6] = [_line(90, 110, "West"), _line(200, 110, "10.07 ms")]
    elif fault == "misplaced_header":
        drawings[2]["rect"] = fitz.Rect(170, 70, 170, 81)
    elif fault == "no_caption":
        lines.pop(8)
    else:
        drawings.extend([{"type": "s", "rect": fitz.Rect(280, d["rect"].y0, 280, d["rect"].y1)}
                         for d in drawings[2:]])
    assert not simple_ruled_tables(page, data)


def test_repeated_rules_have_one_line_of_cells_on_either_side():
    page = _page((82, 83, 94, 106, 118))
    lines = [_line(80, 58, "Table 8. Displacements")]
    for pos, (name, value) in enumerate([("Trial", "Error"), ("A", "1.91"), ("B", "0.99"), ("C", "0.76"), ("D", "0.63")]):
        y = 76 + pos * 12
        lines += [_line(90, y, name), _line(230, y, value)]
    (_, rows), = simple_ruled_tables(page, {"blocks": [{"lines": lines}]})
    assert rows[-1] == ["D", "0.63"] and len(rows) == 5


@pytest.mark.parametrize("change", ["off_grid", "uncaptioned", "incomplete", "untrusted", "rotated", "too_few_lines"])
def test_ambiguous_physical_columns_do_not_replace_existing_table_detection(change):
    data = _example()
    lines = data["blocks"][0]["lines"]
    page = _page()
    if change == "off_grid":
        lines[5] = _line(222, 103, "9.8 ms")
    elif change == "uncaptioned":
        lines[7] = _line(38, 132, "Table 4 shows the measurement.", 300)
    elif change == "incomplete":
        del lines[5]
    elif change == "untrusted":
        lines[0] = _line(90, 77, "<script>")
    elif change == "rotated":
        page = _page(rotation=90)
    else:
        page = _page((70, 84))
    assert not simple_ruled_tables(page, data)


def test_only_repeated_collapsed_phrases_inside_the_detector_rectangle_are_rejected():
    rect = fitz.Rect(30, 70, 380, 180)
    data = _example()
    bad = "| Thetrainingdatacontained | records |\n| Thetestingdatacontained | only |"
    assert swallows_prose(data, rect, bad)
    assert not swallows_prose(data, fitz.Rect(80, 70, 340, 124), bad)
    assert not swallows_prose(data, rect, bad.splitlines()[0])
    assert not swallows_prose(data, rect, "| The | training | data | contained |\n| The | testing | data | contained |")


def test_fallback_cannot_convert_the_whole_page_to_one_false_grid(tmp_path, monkeypatch):
    data = _example()
    wrong = "| Summary | Results |\n| --- | --- |\n| Thetrainingdatacontained | 1 |\n| Thetestingdatacontained | 2 |"
    monkeypatch.setattr(tables, "_snapshot_page_tables", lambda *a, **kw: [])
    monkeypatch.setattr(tables, "_extract_tables_by_pdfplumber", lambda *a: [(fitz.Rect(30, 70, 380, 180), wrong)])
    args = {"pdf_path": tmp_path / "report.pdf", "page_dict": data, "use_pdfplumber_fallback": True}
    assert not tables._extract_tables_by_layout(_page(()), **args)
    (rect, grid), = tables._extract_tables_by_layout(_page(), **args)
    assert rect.y1 == 124 and "| West | 10.07 ms |" in grid and "contained" not in grid


@pytest.mark.parametrize("n", [1, 7])
def test_technical_table_labels_are_not_author_names_in_frontmatter(n):
    raw = (f"<!-- kb_page: {n} -->\n\n| Parameter | Setting |\n| --- | --- |\n"
           "| Spectral Filters | 780/10 nm Bandpass, Optical Depth 6+ |\n| Imaging Lens Focal Length | 75 mm |")
    fixed = postprocess_markdown(postprocess_markdown(raw))
    assert "| Spectral Filters | 780/10 nm Bandpass, Optical Depth 6+ |" in fixed
    assert "| Imaging Lens Focal Length | 75 mm |" in fixed


def test_one_pdf_block_with_a_table_and_a_caption_preserves_text_outside_the_rules(tmp_path):
    from kb.converter.config import ConvertConfig
    from kb.converter.pipeline import PDFConverter

    pdf = tmp_path / "response.pdf"
    with fitz.open() as doc:
        p = doc.new_page(width=420, height=600)
        for y in (70, 82, 106):
            p.draw_line((80, y), (340, y))
        for y, label, value in [(80, "Direction", "Delay"), (92, "East", "17.36 ms"), (104, "West", "28.45 ms")]:
            p.insert_text((90, y), label, fontsize=9)
            p.insert_text((220, y), value, fontsize=9)
        p.insert_text((38, 116), "Table 4: Instrument response for trials with fixed exposure.", fontsize=9)
        p.insert_text((38, 144), "The training data contained records from three years.", fontsize=10)
        doc.save(pdf)
    folder = tmp_path / "converted"
    config = ConvertConfig(
        pdf_path=pdf, out_dir=folder, translate_zh=False, start_page=0, end_page=-1,
        skip_existing=False, keep_debug=False, llm=None, speed_mode="no_llm",
    )
    PDFConverter(config).convert(str(pdf), str(folder))
    text = (folder / "output.md").read_text(encoding="utf-8")
    assert text.count("<!-- kb_page: 1 -->") == 1
    assert text.count("17.36") == text.count("28.45") == 1
    assert "| East | 17.36 ms |" in text and "| West | 28.45 ms |" in text
    assert text.count("Instrument response for trials") == 1
    assert "training data contained records" in text


def _single_divider():
    rows = [
        ["# Trials", "1/10", "5/10", "10/10"],
        ["Direct", "0.5432", "0.2178", "0.1342"],
        ["Two steps", "0.1837", "0.158", "0.0765"],
    ]
    lines = [_line(110, 56, "Table 4: Errors on held-out trials", 200)]
    for y, row in zip((76, 92, 104), rows):
        lines.extend(_line(x, y, text) for x, text in zip((90, 170, 230, 280), row))
    lines.append(_line(15, 135, "The test set also contains several pairs.", 389))
    return _page((84,)), {"blocks": [{"lines": lines}]}, rows


def test_single_divider_needs_a_standalone_header_and_a_gap_after_the_data():
    page, data, expected = _single_divider()
    (box, rows), = simple_ruled_tables(page, data)
    assert 56 < box[1] < 76 and 104 < box[3] < 135
    assert rows == expected


@pytest.mark.parametrize("fault", ["caption", "cell", "prose", "overlap", "misaligned", "text", "split", "rule"])
def test_single_divider_never_truncates_an_unconfirmed_grid(fault):
    page, data, _ = _single_divider()
    lines = data["blocks"][0]["lines"]
    if fault == "caption":
        lines[0]["spans"][0]["text"] = "Figure 4: Errors"
    elif fault == "cell":
        del lines[8]
    elif fault == "prose":
        lines[-1] = _line(10, 116, "The last row continues into this paragraph.", 369)
    elif fault == "overlap":
        lines.append(_line(15, 104, "A partial line", 75))
    elif fault == "misaligned":
        lines[6] = _line(180, 92, "0.5432")
    elif fault == "text":
        lines[8]["spans"][0]["text"] = "see text"
    elif fault == "split":
        lines[-1] = _line(90, 135, "Repeated stats")
    else:
        page.get_drawings().append({"type": "s", "rect": fitz.Rect(166, 74, 166, 120)})
    assert not simple_ruled_tables(page, data)
