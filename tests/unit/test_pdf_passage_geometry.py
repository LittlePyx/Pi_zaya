"""Check the selected PDF area against physical glyphs, including figures in adjacent lines."""
from __future__ import annotations

from contextlib import contextmanager

import fitz
import pytest

from kb.figure_inspection import _page_highlight, locate_pdf_page_highlight_boxes
from kb.pdf_passage_geometry import _fold, _occurrences, passage_geometry


@contextmanager
def _sheet(lines, *, rotation=0):
    with fitz.open() as doc:
        page = doc.new_page(width=420, height=720)
        for offset, line in enumerate(lines):
            page.insert_text((28, 45 + 13 * offset), line, fontsize=10)
        page.set_rotation(rotation)
        yield page


def _marked(page, boxes):
    transform = page.rotation_matrix
    width, height = page.rect.width, page.rect.height
    marked = []
    for x0, y0, x1, y1, word, *_ in page.get_text("words"):
        point = fitz.Point((x0 + x1) / 2, (y0 + y1) / 2) * transform
        if any(b["x"] <= point.x / width <= b["x"] + b["w"]
               and b["y"] <= point.y / height <= b["y"] + b["h"] for b in boxes):
            marked.append(word)
    return " ".join(marked)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_complete_selection_covers_late_numbers_not_the_next_column(rotation):
    lines = [f"Sensor {i} recorded a gain of {i + 68} dB." for i in range(30)]
    quote = " ".join(lines[2:-1])
    with _sheet(lines, rotation=rotation) as page:
        for i in range(len(lines)):
            page.insert_text((255, 45 + i * 13), f"Other reading {900 + i}")
        kind, boxes = _page_highlight(page, quote)
        assert kind == "passage" and len(boxes) >= 27
        assert all(0 <= b["x"] < b["x"] + b["w"] <= 1 and 0 <= b["y"] < b["y"] + b["h"] <= 1
                   for b in boxes)
        assert _marked(page, boxes) == quote
        assert locate_pdf_page_highlight_boxes(page, quote) == boxes


@pytest.mark.parametrize("text", ["final", "flat", "offer"])
def test_zero_width_ligature_tail_requires_the_same_span_and_touching_edge(text, monkeypatch):
    with _sheet([text]) as page:
        payload = page.get_text("rawdict")
        spans = payload["blocks"][0]["lines"][0]["spans"]
        chars = spans[0]["chars"]
        i = text.index("f") + 1
        left = chars[i - 1]["bbox"]
        chars[i]["bbox"] = (left[2], left[1], left[2], left[3])
        monkeypatch.setattr(page, "get_text", lambda *args, **kwargs: payload)
        kind, boxes = passage_geometry(page, text)
        assert kind == "passage" and boxes
        assert passage_geometry(page, text[:i]) == ("none", [])
        chars[i]["bbox"] = (left[2] + 1, left[1], left[2] + 1, left[3])
        assert passage_geometry(page, text) == ("none", [])
        chars[i]["bbox"] = (left[2], left[1], left[2], left[3])
        spans[:] = [{"chars": chars[:i]}, {"chars": chars[i:]}]
        assert passage_geometry(page, text) == ("none", [])


def test_nearby_high_letter_does_not_leak_into_a_tight_line():
    with _sheet(["First line of results."]) as page:
        page.insert_text((30, 48.9), "x", fontsize=10)
        kind, boxes = passage_geometry(page, "First line of results.")
        assert kind == "passage" and _marked(page, boxes) == "First line of results."


def test_do_not_guess_between_two_occurrences_even_when_one_wraps():
    with _sheet(["The thermomechanical shift was 17 nm.", "The thermo-", "mechanical shift was 17 nm."]) as page:
        assert _page_highlight(page, "The thermomechanical shift was 17 nm.") == ("ambiguous", [])
        assert locate_pdf_page_highlight_boxes(page, "shift was 17 nm") == []
    with _sheet(["The thermo-", "mechanical shift was 17 nm.", "Next measurement was 71 nm."]) as page:
        kind, boxes = _page_highlight(page, "thermomechanical  shift was 17 nm.")
        assert kind == "passage" and _marked(page, boxes) == "thermo- mechanical shift was 17 nm."


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_table_row_requires_every_cell_on_one_physical_line(rotation):
    with _sheet([], rotation=rotation) as page:
        def insert(y, split, score):
            for x, text in ((25, "Detector B"), (160, split), (280, score)):
                page.insert_text((x, y), text, fontsize=10)

        insert(55, "control", "4.2")
        insert(75, "tuned", "-8.1%")
        quote = "| Detector B | tuned | -8.1% |"
        kind, boxes = _page_highlight(page, quote)
        assert kind == "passage" and len(boxes) == 3
        assert _marked(page, boxes) == "Detector B tuned -8.1%"
        assert _page_highlight(page, "| Detector B | tuned | 4.2 |") == ("none", [])
        assert _page_highlight(page, "| Detector B | tuned | -8.1 |") == ("none", [])
        assert _page_highlight(page, "| 4.2 | Detector B | tuned |") == ("none", [])
        insert(95, "tuned", "-8.1%")
        assert _page_highlight(page, quote) == ("ambiguous", [])


@pytest.mark.parametrize("query", [
    "A measured current of 5.2 mA", "A measured current of -52 mA",
    "A measured current of -5.2 MA", "5.2 mA", "2 mA", "A measured current of -5",
    "A measured current of -5.2 m", "measured current of +5.2 mA",
])
def test_partial_phrases_and_changed_values_are_never_full_passages(query):
    with _sheet(["A measured current of -5.2 mA was recorded."]) as page:
        assert passage_geometry(page, query) == ("none", [])
        assert _page_highlight(page, query)[0] in {"partial", "none"}


def test_partial_locator_is_distinct_from_a_literal_or_ambiguous_selection():
    with _sheet(["Calibration of the optical sensor was complete.", "Excerpt from Table 5."]) as page:
        kind, boxes = _page_highlight(page, "Calibration of the optical sensor was complete. Other statement absent.")
        assert kind == "partial" and boxes
        assert _page_highlight(page, "see Table 5 for additional conditions")[0] == "partial"
        assert _page_highlight(page, "unrelated hypothetical values") == ("none", [])
        assert _page_highlight(page, "  ") == ("none", [])


def test_ligatures_keep_scientific_distinctions_and_hyphens_do_not_bridge_blocks():
    assert _fold("ﬁ") == "fi"
    assert _fold("³") != _fold("3") and _fold("₂") != _fold("2")
    assert list(_occurrences("inter-\nnal data", "internal data")) == [(0, 15)]
    assert not list(_occurrences("inter-\n\nnal data", "internal data"))
    assert not list(_occurrences("1-\n20 mW", "120 mW"))
    assert not list(_occurrences("1 20 mW", "120 mW"))
    assert not list(_occurrences("10³ signals", "103 signals"))
    assert len(set(_occurrences("测量测量测量", "测量测量"))) == 2


def test_incomplete_scientific_tokens_do_not_become_whole_passages():
    for original, short in (
        ("10³ signals", "10"), ("10⁻³ signals", "10"), ("10^3 samples", "10"),
        ("10³ signals", "³ signals"), ("Voltage − 5.3 mV", "5.3 mV"),
        ("p = .50 mV", "50 mV"), ("p = 1.50 mV", ".50 mV"),
        ("H₂O", "H"), ("H₂O", "O"), ("Surface 0.5 cm²", "Surface 0.5 cm"),
        ("Dose 10 μm", "Dose 10 μ"), ("Error 50%", "Error 50"), ("Error 50 %", "Error 50"),
        ("gain 5.2 dB", "gain 5."), ("gain 1e-5 dB", "-5 dB"),
    ):
        assert not list(_occurrences(original, short)), (original, short)
        assert list(_occurrences(original, original)) == [(0, len(original))]
    assert list(_occurrences("测量值为10⁻³伏。", "10⁻³")) == [(4, 8)]
    assert list(_occurrences("5.2 mA, −5.2 mA", "5.2 mA")) == [(0, 6)]


def test_reader_audit_rejects_boxes_that_miss_the_last_measurement_or_include_another_line(tmp_path):
    from tools.research_qa.audit_pdf_glyphs import check_centers

    path = tmp_path / "example.pdf"
    lines = ["The observed voltage was", "12.5 mV.", "The next result was 24.0 mV."]
    quote = " ".join(lines[:2])
    with _sheet(lines, rotation=90) as page:
        page.parent.save(path)
        boxes = locate_pdf_page_highlight_boxes(page, quote)
    coords = [[box[k] for k in "xywh"] for box in boxes]
    assert check_centers(path, 1, quote, coords)["digits"] == 3
    with pytest.raises(ValueError, match="missed 5 "):
        check_centers(path, 1, quote, coords[:-1])
    with pytest.raises(ValueError, match="missed 0 and included"):
        check_centers(path, 1, quote, [[0, 0, 1, 1]])
    with pytest.raises(ValueError, match="unique"):
        check_centers(path, 1, "mV", coords)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_table_header_and_first_row_are_one_contiguous_occurrence(rotation):
    quote = "| Setting | Q | R |\n| --- | :---: | ---: |\n| Rate (ms) | 45 | 83 |"
    with _sheet([], rotation=rotation) as page:
        for y, cells in [(45, ("Setting", "Q", "R")), (60, ("Rate (ms)", "45", "83")),
                         (75, ("Other", "11", "22"))]:
            for x, s in zip((25, 130, 250), cells):
                page.insert_text((x, y), s, fontsize=10)
        kind, boxes = _page_highlight(page, quote)
        assert kind == "passage" and len(boxes) == 6
        assert _marked(page, boxes) == "Setting Q R Rate (ms) 45 83"
        for old, new in [("Q", "X"), ("45", "11"), ("ms", "s"), (":---:", "1"),
                         ("Rate (ms) | 45 | 83", "Other | 11 | 22")]:
            assert _page_highlight(page, quote.replace(old, new)) == ("none", [])


@pytest.mark.parametrize(("offset", "spacing", "extra"), [(60, 14, False), (0, 75, False), (0, 14, True)])
def test_do_not_join_misaligned_or_nonadjacent_pdf_rows(offset, spacing, extra):
    with _sheet([]) as page:
        for x, value in ((35, "Device"), (155, "Duration")):
            page.insert_text((x, 30), value, fontsize=10)
        if extra:
            page.insert_text((350, 32), "other column", fontsize=10)
        for x, value in ((35, "Beta"), (155 + offset, "42")):
            page.insert_text((x, 30 + spacing), value, fontsize=10)
        quote = "| Device | Duration |\n| --- | --- |\n| Beta | 42 |"
        assert _page_highlight(page, quote) == ("none", [])
