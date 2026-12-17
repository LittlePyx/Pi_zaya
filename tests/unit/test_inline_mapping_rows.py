"""An overprinted mapping sign and scripts must survive both conversion and PDF lookup."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import fitz
import pytest

from kb.converter import inline_mapping_rows as maps
from kb.converter.pdf_inline_measurements import _source, inline_measurements

_POINT = (137, 50)


def _run(font, text, x, y=50, size=10):
    chars = []
    for c in text:
        right = x if c == "7" and font == "CMSY10" else x + size * .5
        chars.append({"c": c, "origin": (x, y), "bbox": (x, y - size, right, y + 1)})
        x = right
    return {"font": font, "size": size, "origin": chars[0]["origin"], "chars": chars}


def _line(*spans):
    rect = fitz.Rect()
    for span in spans:
        for c in span["chars"]:
            rect.include_rect(c["bbox"])
    return {"dir": (1, 0), "spans": list(spans), "bbox": tuple(rect)}


def _rows():
    return [{"lines": [
        _line(_run("Serif", "For each map we use ", 20),
              _run("CMMI10", "x", 120), _run("CMMI7", "r", 125, 46, 7)),
        _line(_run("Serif", "avg", 125, 52, 7), _run("CMSY10", "7→", 137),
              _run("CMMI10", "y", 142), _run("CMMI7", "s", 147, 52, 7),
              _run("CMR5", "2", 151, 50, 5), _run("Serif", " as indicated.", 154)),
    ]}]


def test_mapping_run_records_a_printed_pair_and_rechecks_the_same_characters(monkeypatch):
    rows = _rows()
    before = deepcopy(rows)
    monkeypatch.setattr(maps, "_maps", lambda *_: {("CMSY10", _POINT)})
    rendered = inline_measurements(None, rows, raw=True)
    line, = rendered[0]["lines"]
    assert line["verified_prose"]
    expected = r"For each map we use $x^{r}_{avg}\mapsto y_{s^{2}}$ as indicated."
    assert _source(line) == expected == line["printed_comparison"]
    chars = line["spans"][0]["chars"]
    assert "".join(c["c"] for c in chars) == expected
    at = expected.index(r"\mapsto")
    assert {c["bbox"] for c in chars[at:at + 7]} == {(137, 40, 142, 51)}
    assert rows == before
    assert inline_measurements(None, rows, raw=True, operators_only=True) == before


@pytest.mark.parametrize("fault", [
    "literal", "offset", "unknown", "wrong_face", "missing_glyph", "overlap", "detached", "rotated",
    "flattened", "wrong_side", "unsupported",
])
def test_mapping_with_uncertain_ink_or_script_stays_untouched(monkeypatch, fault):
    rows = _rows()
    lines = rows[0]["lines"]
    runs = lines[1]["spans"]
    mark = runs[1]["chars"][0]
    if fault == "literal":
        mark["bbox"] = (136, 40, 137, 51)
    elif fault == "offset":
        mark["origin"] = (136, 50)
    elif fault == "wrong_face":
        runs[1]["font"] = "Text"
    elif fault == "missing_glyph":
        runs[1]["chars"].pop()
    elif fault == "overlap":
        runs[2]["chars"][0]["origin"] = (128, 50)
    elif fault == "detached":
        lines[0]["spans"][-1]["chars"][0]["origin"] = (129, 46)
    elif fault == "rotated":
        lines[0]["dir"] = (0, 1)
    elif fault == "flattened":
        runs[-2]["chars"][0]["origin"] = (151, 52)
    elif fault == "wrong_side":
        runs[0]["chars"][0]["origin"] = (125, 50)
    elif fault == "unsupported":
        runs[2]["chars"][0]["c"] = "\ufffd"
    monkeypatch.setattr(maps, "_maps", lambda *_: set() if fault == "unknown" else {("CMSY10", _POINT)})
    before = deepcopy(rows)
    assert inline_measurements(None, rows, raw=True) == before == rows


@pytest.mark.parametrize("fault", ["", "separate", "other", "missing", "reversed", "alias", "format"])
def test_cid_alone_cannot_identify_an_overlay(monkeypatch, fault):
    refs = [(7, "ttf" if fault == "format" else "pfa", "Type1", "ABCDEF+CMSY10")]
    if fault == "alias":
        refs.append((8, "pfa", "Type1", "UVWXYZ+CMSY10"))
    gids = [(65533, 2, _POINT, None), (8594, 1, (140, 50) if fault == "separate" else _POINT, None)]
    if fault == "reversed":
        gids.reverse()
    if fault == "missing":
        gids.pop()
    page = SimpleNamespace(
        get_fonts=lambda: refs, get_texttrace=lambda: [{"font": "CMSY10", "chars": gids}],
        parent=SimpleNamespace(extract_font=lambda *_: (None, None, None, b"example")),
    )
    monkeypatch.setattr(fitz, "Font", lambda **_: SimpleNamespace(glyph_count=3, this=None))
    names = {2: "seven" if fault == "other" else "mapsto", 1: "arrowright"}
    monkeypatch.setattr(fitz.mupdf, "fz_get_glyph_name2", lambda _, i: names[i])
    assert maps._maps(page, {"CMSY10"}) == (set() if fault else {("CMSY10", _POINT)})


def test_only_unfinished_mappings_take_a_single_following_physical_line(monkeypatch):
    monkeypatch.setattr(maps, "_maps", lambda *_: {("CMSY10", _POINT)})
    rows = _rows()
    last = rows[0]["lines"][-1]["spans"][-1]
    last["chars"][-1]["c"] = ","
    rest = _line(_run("CMSY10", "L", 20, 62), _run("Serif", " and another term.", 26, 62))
    other = _line(_run("Serif", "Separate terms go here.", 20, 74))
    rows[0]["lines"].extend([rest, other])
    first, follow, unchanged = inline_measurements(None, rows, raw=True)[0]["lines"]
    assert first["verified_prose"] and follow["printed_comparison"] == r"$\mathcal{L}$ and another term."
    assert unchanged == other
    last["chars"][-1]["c"] = "."
    assert inline_measurements(None, rows, raw=True)[0]["lines"][1:] == [rest, other]
