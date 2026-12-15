from __future__ import annotations

import pytest


def _span(text, x, baseline=30, size=10, font="CMMI10", width=6):
    return {"text": text, "font": font, "size": size,
            "origin": (x, baseline), "bbox": (x, baseline - size, x + width, baseline + size / 3)}


@pytest.mark.parametrize("font, expected", [
    ("CMSY10", r"\mathcal{J}"), ("ABCDEF+CMSY7", r"\mathcal{J}"),
    ("CMMI10", "J"), ("Times-Italic", "J"), ("unknownCMSY10", "J"),
])
def test_partition_style_comes_from_known_pdf_font_only(font, expected):
    from kb.converter.pdf_math_geometry import styled_span_text
    assert styled_span_text(_span("J", 10, font=font)) == expected


@pytest.mark.parametrize(("texts", "expected"), [
    (["Observed 2", ".", "038 seconds."], "Observed 2.038 seconds."),
    (["Range 13", "–", "39 Hz."], "Range 13–39 Hz."),
    (["Time 5", ".1", "ms per trial."], "Time 5.1ms per trial."),
    (["Width 32", "×", "24 pixels."], "Width 32×24 pixels."),
    (["Rate 0.", "75 %."], "Rate 0.75 %."),
    (["Last 120", "k"], "Last 120k"),
    (["12", "kg"], "12 kg"),
    (["test32", "k"], "test32 k"),
    (["1", "2"], "1 2"),
    (["3", "−", "2"], "3 − 2"),
])
def test_font_runs_join_only_touching_numeric_tokens(texts, expected):
    from kb.converter.pdf_numeric_spans import line_text
    assert line_text([_span(t, 10 + 6 * i) for i, t in enumerate(texts)]) == expected


@pytest.mark.parametrize("separator", [
    _span(".", 16, 27, 7), _span(".", 19), _span(" .", 16), _span(".", 16, 34),
    _span(" ", 16), {"text": "."},
])
def test_gaps_missing_geometry_and_script_changes_do_not_create_decimals(separator):
    from kb.converter.pdf_numeric_spans import line_text
    assert "3.14" not in line_text([_span("3", 10), separator, _span("14", 22)])


def test_prose_requires_a_smaller_raised_signed_exponent_not_a_baseline_minus_or_a_note():
    from kb.converter.pdf_numeric_spans import line_text
    from kb.converter.page_line_classification import looks_like_mixed_math_prose_line

    intro = _span("The measured response was close to 10", 10)
    raised = [_span("−", 16, 26, 7), _span("3", 22, 26, 7)]
    text = line_text([intro, *raised, _span(". The conditions varied.", 28)])
    assert text == "The measured response was close to $10^{-3}$. The conditions varied."
    assert looks_like_mixed_math_prose_line(text)
    for other in ([_span("−", 16), _span("3", 22)], [_span("3", 16, 26, 7)], [_span("-3", 16, 33, 7)]):
        assert "^" not in line_text([intro, *other])
    assert "^" not in line_text([_span("0.10", 10), *raised])


def test_unsigned_power_requires_an_isolated_math_base_a_raised_digit_and_a_superscript_flag():
    from kb.converter.pdf_numeric_spans import line_text
    from kb.converter.page_line_classification import looks_like_mixed_math_prose_line

    base = _span("10", 16, font="ABCDEF+CMR10")
    power = dict(_span("6", 22, 26, 7, font="CMR7"), flags=5)
    runs = [_span("The process ran for exactly", 10), base, power,
            _span(" ", 28, 26, 7), _span("samples.", 34)]
    text = line_text(runs)
    assert text == "The process ran for exactly $10^{6}$ samples."
    assert looks_like_mixed_math_prose_line(text)
    for ordinary in (dict(base, text="See note 10"), dict(base, font="Times"), dict(base, flags=5)):
        assert "^" not in line_text([ordinary, power])
    for digit in (dict(power, flags=4), dict(power, font="Times"), dict(power, origin=(22, 30))):
        assert "^" not in line_text([base, digit])
    assert line_text([_span("120", 10), _span("k", 18)]) == "120 k"
    assert line_text([_span("120", 10), _span(" k", 16)]).split() == ["120", "k"]


def test_table_preserves_the_unit_power_column_footnote_and_subscript_as_distinct_glyphs():
    from kb.converter.pdf_numeric_spans import line_text
    assert line_text([_span("mm", 10), _span("2", 16, 26, 7)], table=True) == "mm${}^{2}$"
    assert line_text([_span("Area", 10), _span("a", 16, 26, 7)], table=True) == "Area${}^{a}$"
    assert line_text([_span("U", 10), _span("10", 16, 32, 7)], table=True) == "U${}_{10}$"


def test_math_clip_excludes_adjacent_prose_but_keeps_complement_and_partition():
    from kb.converter.pdf_math_geometry import extract_math_raw
    spans = [_span("f", 10), _span("∗", 15, 26, 7, "CMSY7"),
             _span("J", 15, 32.5, 7, "CMSY7"), _span("(x)", 22, width=15),
             _span("J", 38, 31.5, 7), _span("=E[y|x", 44, width=36),
             _span("J", 81, 31.5, 7), _span("c", 87, 29.5, 5), _span("]", 91),
             # A tall next-row symbol overlaps the crop by one point.
             {**_span("∈J", 30, 47, 10, "CMSY10"), "bbox": (30, 37, 42, 55)},
             _span("other", 140)]
    class Page:
        def get_text(self, mode):
            return {"blocks": [{"lines": [{"spans": spans}]}]}
    result = extract_math_raw(Page(), (9, 18, 100, 38))
    assert r"f^{\ast}_{\mathcal{J}}" in result
    assert r"x_{J^{c}}" in result
    assert r"\in" not in result and "other" not in result


def test_only_same_baseline_neighbor_fragments_are_joined():
    from kb.converter.pdf_math_geometry import coalesce_baseline_lines
    lines = [{"bbox": (10, 20, 70, 35), "spans": [_span("we choose J", 10, width=60)]},
             {"bbox": (75, 20, 81, 35), "spans": [_span("=", 75)]},
             {"bbox": (10, 40, 16, 55), "spans": [_span("=", 10, 50)]},
             {"bbox": (310, 20, 316, 35), "spans": [_span("=", 310)]}]
    result = coalesce_baseline_lines(lines)
    assert len(result) == 3
    assert [s["text"] for s in result[0]["spans"]] == ["we choose J", "="]
    assert len(result[1]["spans"]) == len(result[2]["spans"]) == 1


def test_inline_partition_quantifier_is_prose_in_source_index():
    from kb.source_blocks import is_display_equation_block
    assert not is_display_equation_block(r"for each subset J ∈ $\mathcal{J}$.")
    assert is_display_equation_block(r"$$J \in \mathcal{J}$$")


def test_multiline_base_glyphs_do_not_get_invented_scripts():
    from kb.converter.pdf_math_geometry import _linear_script_math
    assert _linear_script_math([_span("x", 10), _span("y", 10, 45)]) == ""
    assert _linear_script_math([_span("x", 10), _span("a", 16, 30, 7)]) == ""


def test_linear_script_decoder_leaves_mixed_prose_to_existing_fallback():
    from kb.converter.pdf_math_geometry import _linear_script_math
    assert _linear_script_math([_span("x", 10), _span("i", 16, 32, 7),
                                _span(" where a is positive", 22, font="Times-Roman", width=100)]) == ""


def test_real_math_rows_and_membership_are_retained():
    from kb.converter.pdf_math_geometry import extract_math_raw
    class Page:
        def get_text(self, mode):
            return {"blocks": [{"lines": [{"spans": [
                _span("J", 10), _span("∈", 17, font="CMSY10"),
                _span("J", 24, font="CMSY10")]}]}]}
    assert extract_math_raw(Page(), (9, 19, 35, 40)) == r"J\in\mathcal{J}"


@pytest.mark.parametrize("glyph", ["ﬀ", "ﬁ", "ﬂ", "ﬃ", "ﬄ"])
def test_ligatures_only_join_the_letters_touching_on_the_same_baseline(glyph):
    from kb.converter.pdf_numeric_spans import line_text
    a, b, c = _span("su", 10), _span(glyph, 16), _span("cient", 22)
    assert line_text([a, b, c]) == "su " + glyph + " cient"
    assert line_text([a, b, c], prose=True) == "su" + glyph + "cient"
    assert line_text([_span("3", 10), b, c], prose=True) == "3 " + glyph + "cient"
    assert line_text([a, b, _span("cient", 26)], prose=True) == "su" + glyph + " cient"
    assert line_text([a, _span(glyph, 16, baseline=26, size=7), c], prose=True) == "su " + glyph + " cient"
    assert line_text([_span("su ", 10), b, c], prose=True).split() == ["su", glyph + "cient"]
    scripts = [_span("N", 10), _span("e", 16, baseline=33, size=7), _span(glyph, 22, baseline=33, size=7)]
    assert line_text(scripts, prose=True) == "N e " + glyph


def test_many_clips_share_only_detached_geometry_in_one_render():
    from kb.converter.pdf_math_geometry import PageMathReader

    class Page:
        def __init__(self, symbol):
            self.symbol = symbol
            self.modes = []

        def get_text(self, mode):
            self.modes.append(mode)
            span = {**_span("", 10), "chars": [{"c": self.symbol}]}
            return {"blocks": [{"image": b"data"}, {"lines": [{"spans": [
                span, _span("i", 16, baseline=33, size=7), _span("z", 10, baseline=70),
            ]}]}]}

    page, other = Page("x"), Page("y")
    first, second = PageMathReader(page), PageMathReader(other)
    assert first.read((10, 19, 10, 40)) == "" and not page.modes
    assert first.read((9, 19, 25, 40)) == "x_{i}"
    assert second.read((9, 19, 25, 40)) == "y_{i}"
    assert first.read((9, 59, 25, 80)) == "z"
    assert first.read((9, 19, 25, 40)) == "x_{i}"
    assert page.modes == other.modes == ["rawdict"]
    assert all("chars" not in span and "image" not in span for _, span in first._spans)
    page.symbol = "w"
    assert PageMathReader(page).read((9, 19, 25, 40)) == "w_{i}"


@pytest.mark.parametrize("fallback", [True, False])
def test_failed_page_read_is_not_memoized(fallback):
    from kb.converter.pdf_math_geometry import PageMathReader

    class Page:
        def get_text(self, mode):
            calls.append(mode)
            if len(calls) == 1 or (mode == "dict" and not fallback):
                raise RuntimeError("temporary text error")
            return {"blocks": [{"lines": [{"spans": [_span("x" if mode == "dict" else "a", 10)]}]}]}

    calls = []
    reader = PageMathReader(Page())
    assert reader.read((9, 19, 25, 40)) == ("x" if fallback else "")
    for _ in range(2):
        assert reader.read((9, 19, 25, 40)) == "a"
    assert calls == ["rawdict", "dict", "rawdict"]
