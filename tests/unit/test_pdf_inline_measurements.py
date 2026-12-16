from __future__ import annotations

from copy import deepcopy

import fitz
import pytest

from kb.converter.pdf_inline_measurements import _source, inline_measurements
from kb.converter.printed_math_signs import _shape
from kb.pdf_passage_geometry import passage_geometry


def _run(page, x, y, value, size=10):
    page.insert_text((x, y), value, fontsize=size)
    # Keep real character boxes, then simulate the broken text-layer operator.
    spans = [s for b in page.get_text("rawdict")["blocks"] for line in b["lines"] for s in line["spans"]]
    span = spans[-1]
    assert "".join(c["c"] for c in span["chars"]) == value
    return span


def _line(*spans):
    area = fitz.Rect()
    for span in spans:
        area |= fitz.Rect(span["bbox"])
    return {"bbox": tuple(area), "dir": (1, 0), "spans": list(spans)}


def _errors(page, fault=""):
    head = _run(page, 30, 80, "The reported value was -2.33")
    x = head["bbox"][2]
    upper = _run(page, x, 76, "-0.28" if fault == "ink" else "+0.28", 7)
    upper["chars"][0]["c"] = "þ"
    lower = _run(page, x + (2 if fault == "shift" else 0), 83 if fault != "line" else 95, "-0.19", 7)
    end = _run(page, upper["bbox"][2] + 2, 80, " with calibration.")
    a, b = _line(head, upper), _line(lower, end)
    if fault == "rotation":
        b["dir"] = (0, 1)
    if fault == "order":
        lower["chars"][1:3] = lower["chars"][1:3][::-1]
    if fault == "gap":
        upper["chars"][2]["c"] = " "
    if fault == "block":
        return [{"lines": [a]}, {"lines": [b]}]
    return [{"lines": [a, b] if fault != "missing" else [a]}]


def test_physical_row_and_both_limits_use_identical_boxes_for_conversion_and_lookup(monkeypatch):
    with fitz.open() as doc:
        page = doc.new_page()
        blocks = _errors(page)
        original = deepcopy(blocks)
        detached = deepcopy(blocks)
        for line in detached[0]["lines"]:
            for span in line["spans"]:
                span["text"] = "".join(c["c"] for c in span.pop("chars"))
        monkeypatch.setattr(page, "get_text", lambda *a, **kw: {"blocks": blocks})
        expected = "The reported value was $-2.33^{+0.28}_{-0.19}$ with calibration."
        for lines in (inline_measurements(page, detached), inline_measurements(page, blocks, raw=True)):
            row, = lines[0]["lines"]
            assert row["verified_prose"] and _source(row) == expected
        state, boxes = passage_geometry(page, expected)
        assert state == "passage" and len(boxes) == 1 and boxes[0]["h"] * page.rect.height > 7
        for error in [expected.replace("+", "-"), expected.replace("0.19", "0.18"),
                      expected.replace("_{-0.19}", ""), "2.33", "-0.19", expected.replace("-2.33", "2.33")]:
            assert passage_geometry(page, error) == ("none", [])
        assert original == blocks
        detached[0]["lines"][-1]["bbox"] = (500, 80, 600, 90)
        assert inline_measurements(page, detached) == detached


@pytest.mark.parametrize("fault", ["ink", "shift", "line", "rotation", "order", "gap", "block", "missing"])
def test_unverified_estimates_are_preserved_without_partial_rewrites(fault):
    with fitz.open() as doc:
        page = doc.new_page()
        blocks = _errors(page, fault)
        assert inline_measurements(page, blocks, raw=True) == blocks


def test_plus_minus_requires_ink_and_a_number_on_the_same_baseline(monkeypatch):
    with fitz.open() as doc:
        page = doc.new_page()
        first = _run(page, 30, 70, "Signal strength was 23.5 ")
        x = first["bbox"][2]
        tail = _run(page, x + 8, 70, " 0.41 units.")
        box = (x, 62, x+8, 72)
        symbol = dict(first, origin=(x, 70), bbox=box, chars=[dict(origin=(x, 70), bbox=box, c="\x02")])
        blocks = [{"lines": [_line(first, symbol, tail)]}]
        monkeypatch.setattr(page, "get_text", lambda *a, **kw: {"blocks": blocks})
        page.draw_line((x+4, 63), (x+4, 70), width=.42)
        page.draw_line((x+.5, 66.5), (x+7.5, 66.5), width=.42)
        assert inline_measurements(page, blocks, raw=True) is blocks
        page.draw_line((x+.5, 70), (x+7.5, 70), width=.42)
        quote = "Signal strength was 23.5 ± 0.41 units."
        assert passage_geometry(page, quote)[0] == "passage"
        for wrong in [quote.replace("±", "+"), quote.replace("±", "-"), "23.5", "0.41"]:
            assert passage_geometry(page, wrong) == ("none", [])
        page.set_rotation(90)
        assert inline_measurements(page, blocks, raw=True) is blocks


def test_incomplete_or_overlapping_rails_cannot_match_operators():
    def detect(stroke):
        return _shape(bytes(0 if stroke(x, y) else 255 for y in range(60) for x in range(41)), 41, 60)

    def bars(x, y):
        return 3 <= x <= 37 and (25 <= y <= 26 or 36 <= y <= 37)

    assert detect(bars) == "="
    assert not detect(lambda x, y: bars(x, y) or x == 21 and 25 <= y <= 36)
    assert not detect(lambda x, y: bars(x, y) and (y <= 26 or x < 29))
    assert not detect(lambda x, y: x == 20 and 12 <= y <= 46 or 3 <= x <= 37 and y in (29, 42))


@pytest.mark.parametrize("printed, expected", [("/", "1/4"), ("=", "1=4"), ("?", None)])
def test_fraction_bar_and_equality_both_require_printed_proof(monkeypatch, printed, expected):
    from kb.converter.pdf_reference_text import reference_blocks
    from tools.research_qa.printed_script_audit import printed_operators

    with fitz.open() as doc:
        page = doc.new_page()
        first = _run(page, 30, 70, "Mass ratio q ")
        a = first["bbox"][2]
        middle = _run(page, a + 8, 70, " 1")
        b = middle["bbox"][2]
        tail = _run(page, b + 8, 70, "4 after calibration.")

        def symbol(x, code):
            box = (x, 62, x+8, 72)
            return dict(first, origin=(x, 70), bbox=box, chars=[dict(origin=(x, 70), bbox=box, c=code)])

        def equals(x):
            for y in (66, 68):
                page.draw_line((x+.5, y), (x+7.5, y), width=.45)

        equals(a)
        if printed == "/":
            page.draw_line((b+6.5, 62.3), (b+1.5, 71.7), width=.45)
        elif printed == "=":
            equals(b)
        line = _line(first, symbol(a, "¼"), middle, symbol(b, "="), tail)
        blocks = [{"lines": [line]}]
        original = deepcopy(blocks)
        monkeypatch.setattr(page, "get_text", lambda *a, **kw: {"blocks": blocks})
        converted = inline_measurements(page, blocks, raw=True)
        assert reference_blocks(page, {"blocks": blocks}) == converted
        if expected:
            full = f"Mass ratio q = {expected} after calibration."
            assert _source(converted[0]["lines"][0]) == full
            assert _source(printed_operators(page, line)) == full
            assert passage_geometry(page, full)[0] == "passage"
            assert passage_geometry(page, full.replace("q =", "q ¼")) == ("none", [])
        else:
            assert converted == blocks
        assert blocks == original


def test_true_quarter_is_not_an_equals_sign():
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((30, 70), "The response at ¼ speed was unchanged.")
        rows = page.get_text("rawdict")["blocks"]
        assert "¼" in _source(rows[0]["lines"][0])
        assert inline_measurements(page, rows, raw=True) == rows
        assert passage_geometry(page, "The response at = speed was unchanged.") == ("none", [])
