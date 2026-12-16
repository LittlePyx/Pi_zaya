from __future__ import annotations

import pytest

from kb.converter.pdf_math_geometry import _math_in_clip, _math_spans
from kb.converter.pdf_numeric_spans import line_text
from kb.converter.post_processing import postprocess_markdown
from kb.pdf_passage_layout import PassageLayout


def _span(text, left, right, y=30, size=10):
    return {"text": text, "bbox": (left, y - size * .8, right, y + size * .2),
            "origin": (left, y), "size": size, "font": "Roman"}


def _runs():
    return [
        _span("The first measured signal (", 0, 120),
        _span("P", 120, 126), _span("i", 126, 129, 31.5, 7),
        _span("∝", 134, 140), _span("B", 145, 151), _span("n", 151, 154, 31.5, 7),
        _span("e", 154.5, 159), _span("−", 159, 163, 26, 7),
        _span("3", 163, 167, 26, 7), _span("β", 167, 171, 26, 7),
        _span(") was observed again.", 171.5, 270),
    ]


def _fallback(spans):
    import fitz

    raw = {"blocks": [{"lines": [{"spans": spans}]}]}
    return _math_in_clip(_math_spans(raw), fitz.Rect(-1, 5, 280, 40))


def _locate(runs, quote):
    layout = PassageLayout()
    values = [a["text"] for a in runs]
    layout.record(runs, values, 0)
    return list(layout.ranges("".join(values), quote, set()))


def test_fallback_keeps_adjacent_fonts_in_the_same_raised_script():
    runs = _runs()
    runs[7]["font"], runs[9]["font"] = "Symbols", "Greek"
    assert "e^{−3β}" in _fallback(runs)
    runs[7]["text"] = "+"
    runs[8]["text"] = "2"
    del runs[9]
    assert "e^{+2}" in _fallback(runs)


@pytest.mark.parametrize("i,change", [
    (6, {"origin": None}), (7, {"origin": (159, 30)}), (7, {"size": 10}),
    (8, {"origin": (163, 25)}), (8, {"bbox": (164, 20, 167, 27)}),
    (8, {"size": 6}), (9, {"origin": (167, 31)}), (9, {"origin": (167, 24)}),
    (9, {"size": 0}), (9, {"text": "β+"}), (7, {"text": "±"}),
])
def test_distant_or_nested_scripts_are_not_combined(i, change):
    runs = _runs()
    quote = line_text(runs, prose=True)
    runs[i].update(change)
    assert "e^{−3" not in _fallback(runs)
    assert "e^{" not in line_text(runs, prose=True)
    assert not _locate(runs, quote)


def test_inline_formula_keeps_prose_and_exact_script_boundaries():
    runs = _runs()
    expected = r"The first measured signal ($P_{i} \propto B_{n}e^{-3\beta}$) was observed again."
    assert line_text(runs, prose=True) == expected
    assert postprocess_markdown(postprocess_markdown(expected)).strip() == expected
    assert _locate(runs, expected) == [(0, sum(len(r["text"]) for r in runs))]
    for old, new in (("-3", "+3"), ("3", "2"), ("_", "^"), ("beta", "tau"), ("propto", "approx"),
                     ("_{n}", "n"), ("^{", "_{"), ("measured", "missing")):
        assert not _locate(runs, expected.replace(old, new))


@pytest.mark.parametrize("i,change", [
    (0, {"text": "("}), (10, {"text": ")"}), (10, {"origin": (171.5, 34)}),
    (2, {"origin": (126, 28)}), (2, {"size": 10}), (4, {"bbox": (150, 22, 151, 32)}),
    (3, {"text": "±"}), (5, {"text": "\\alpha"}), (5, {"origin": (151, 30)}),
])
def test_another_location_on_the_page_cannot_supply_the_missing_proof(i, change):
    good = _runs()
    quote = line_text(good, prose=True)
    bad = _runs()
    bad[i].update(change)
    assert "e^{" not in line_text(bad, prose=True)
    good[0]["text"] = "A completely different context ("
    page = ""
    layout = PassageLayout()
    for spans in [bad, good]:
        values = [a["text"] for a in spans]
        layout.record(spans, values, len(page))
        page += "".join(values) + "\n"
    assert not list(layout.ranges(page, quote, set()))


def test_hyphenated_symbol_only_joins_across_an_attested_font_switch():
    runs = _runs()
    runs[:1] = [_span("The measured high-", 0, 80), _span("ℓ", 80, 83), _span("signal (", 87, 120)]
    assert line_text(runs, prose=True).startswith("The measured high-ℓ signal ($")
    runs[1]["bbox"] = (82, 22, 85, 32)
    assert line_text(runs, prose=True).startswith("The measured high- ℓ signal ($")


def test_controls_for_nested_and_incomplete_relations():
    runs = _runs()
    runs[1]["font"] = "CMSY10"
    assert not _locate(runs, line_text(_runs(), prose=True))
    runs = _runs()
    runs.insert(9, _span(".", 167, 168, 26, 7))
    assert "e^{" not in line_text(runs, prose=True)
    runs[8]["text"] = "12"
    runs[9]["text"] = ".5"
    runs[9]["bbox"] = (167, 20, 167.3, 27)
    assert r"e^{-12.5\beta}" in line_text(runs, prose=True)


def test_shorter_source_with_merged_powers_still_needs_the_complete_glyph_stream():
    from kb.converter.pipeline_render_markdown import _complete_script_reading

    source = "V 0  =  (73.25  ±  0.40) km s − 1 Mpc − 1 ,\nΩ n  =  0.2210  ±  0.0083 ,"
    raw = "V_{0}=(73.25±0.40) km s^{−1}Mpc^{−1},\nΩ_{n}=0.2210±0.0083,"
    assert len(raw) < int(.85 * len(source))
    assert _complete_script_reading(raw, source)
    for old, new in (("−1", "1"), ("−1", "+1"), ("3.25", "3.2"), ("73", "7 3"),
                     ("0.40", "040"), ("Mpc", "mpc"), ("±", ""), ("\n", ""), ("Ω", "")):
        assert not _complete_script_reading(raw.replace(old, new, 1), source)
    assert not _complete_script_reading("a_{i} = b_{i}", "a i = b i")
    assert not _complete_script_reading("x^{−2}", "x − 2")


def _overprint():
    return [
        _span("(", 0, 4), {**_span("G", 4, 11), "font": "CMSY10"},
        _span("ˆ", 6.5, 11.5, 27.5), _span("−", 12, 18, 26, 7),
        _span("1", 18, 22, 26, 7), _span("f", 22.5, 28), _span(")", 29, 33),
        _span("j", 33, 36, 31.5, 7), _span("(x) =", 37, 62),
    ]


def test_a_verified_overprint_belongs_to_the_variable_below_the_sign():
    assert _fallback(_overprint()) == r"(\hat{\mathcal{G}}^{−1}f)_{j}(x) ="


@pytest.mark.parametrize("i,change", [
    (1, {"text": "GH"}), (2, {"origin": (6.5, 30)}), (2, {"origin": None}),
    (2, {"size": 7}), (2, {"bbox": (10, 17, 15, 29)}),
    (3, {"origin": (12, 31)}), (4, {"origin": (18, 24)}),
])
def test_a_modifier_alone_cannot_carry_a_merged_exponent(i, change):
    runs = _overprint()
    runs[i].update(change)
    rendered = _fallback(runs)
    assert r"\hat{" not in rendered
    assert "ˆ^{−1}" not in rendered


@pytest.mark.parametrize("mark", ["ˆ", "˜"])
def test_nested_lower_index_below_a_modifier_keeps_the_other_script_groups(mark):
    # The mark and variable are drawn on top of each other inside a subscript.
    # The last, smaller index is below both. It is not a signed exponent.
    spans = [
        _span("q", 0, 5), _span(mark, 5.6, 9.6, 31.5, 7), _span("b", 5, 9, 31.5, 7),
        _span("n", 9, 12, 32.5, 5), _span("(ˆ", 13, 22), _span("b", 17, 22),
        _span("n", 22, 25, 31.5, 7), _span(" |", 25, 31, 31.5),
        _span(" ˆ", 31, 39), _span("κ", 34, 39), _span("n", 39, 42, 31.5, 7),
        _span(") =", 42, 55),
    ]
    rendered = _fallback(spans)
    assert rendered.startswith("q_{") and rendered.count("_{n}") == 3
    assert "b_{n}|ˆκ_{n}" in rendered
