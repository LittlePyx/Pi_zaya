"""A table or the next paragraph must never become part of a figure caption."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import fitz
import pytest

from kb.converter.post_processing import postprocess_markdown
from kb.converter.printed_caption_flow import caption_flow, caption_offset, joined_comparisons, wraps_prose
from kb.converter.text_utils import _looks_like_body_figure_reference_sentence


def _span(text, x, y, size=10, width=None):
    return {"text": text, "size": size, "origin": (x, y),
            "bbox": (x, y - .7 * size, x + (width or .45 * size * len(text)), y + .2 * size)}


def _line(*spans):
    return {"spans": list(spans), "dir": (1, 0), "bbox": (
        min(s["bbox"][0] for s in spans), min(s["bbox"][1] for s in spans),
        max(s["bbox"][2] for s in spans), max(s["bbox"][3] for s in spans),
    )}


def _fixture():
    lines = [
        _line(_span("Fig. 5.", 20, 30)),
        _line(_span("Comparison between the observed and predicted", 57, 30)),
        _line(_span("values of the parameter r", 20, 41, width=112), _span("ref", 132, 37.5, 7)),
        _line(_span("src", 132, 42.5, 7), _span(" at three different sites.", 142, 41)),
        _line(_span("The shaded areas show the local variability.", 20, 52)),
    ]
    captions = [{"bbox": (20, 23, 255, 54), "fig_no": 5}]
    return lines, captions


def test_stacked_limits_and_separate_figure_label_are_one_caption_with_original_boxes():
    lines, caps = _fixture()
    saved = deepcopy(lines)
    result = caption_flow(lines, caps)
    assert result.bbox == caps[0]["bbox"] and lines == saved
    assert len(result.rows) == 3
    assert result.rows[0][1].startswith("Fig. 5. Comparison")
    assert result.rows[1][1] == "values of the parameter $r^{ref}_{src}$ at three different sites."
    assert result.rows[1][0][2] == lines[3]["bbox"][2]
    assert result.rows[-1][1].endswith("local variability.")


@pytest.mark.parametrize(("spans", "expected"), [
    ([_span("temperature T", 20, 41, width=60), _span("x", 80, 42.5, 7), _span("2", 83.2, 43.6, 5)], "$T_{x_{2}}$"),
    ([_span("for x", 20, 41, width=30), _span("s,", 50, 42.5, 7), _span("0.08", 56.3, 42.5, 7)], "$x_{s,0.08}$"),
    ([_span("a rate of 2 km", 20, 41, width=70), _span("−", 90, 37, 7), _span("1", 93, 37, 7)], r"2 $\mathrm{km}^{-1}$"),
    ([_span("for p", 20, 41, width=40), _span("−2τ", 60, 37, 7)], r"$p^{-2\tau}$"),
    ([_span("error in ", 20, 41, width=40), _span("ˆ", 60, 41, width=5), _span("q", 61, 41)], r"$\hat{q}$"),
    ([_span("using (φ/", 20, 41, width=44), _span("m", 64, 41, width=6), _span("ab", 70, 42.5, 7),
      _span(")", 77, 41, width=3), _span("3", 80, 37, 7)], r"$(\phi/m_{ab})^{3}$"),
])
def test_local_notation_has_verifiable_glyphs_and_baselines(spans, expected):
    lines, caps = _fixture()
    lines[2:4] = [_line(*spans)]
    assert caption_flow(lines, caps).rows[1][1].endswith(expected)


@pytest.mark.parametrize("change", [
    lambda l, c: c.append(dict(c[0])),
    lambda l, c: c[0].update(fig_no=4),
    lambda l, c: c[0].update(bbox=(20, 23, 255, 65)),
    lambda l, c: l[3].update(dir=(0, 1)),
    lambda l, c: l[3]["spans"][0].update(size=6),
    lambda l, c: l[3]["spans"][0].update(origin=(132, 46)),
    lambda l, c: l[3]["spans"][1].update(text=" � unknown term."),
    lambda l, c: l[2]["spans"][1].update(text="1..5"),
    lambda l, c: l[2]["spans"][1].update(text="1}"),
    lambda l, c: l[2]["spans"][1].update(text="xyz123"),
    lambda l, c: l[-1]["spans"][0].update(text="Table 2. A different printed block."),
    lambda l, c: l[-1]["spans"][0].update(text="Fig. 6. A different printed block."),
    lambda l, c: l[-1]["spans"][0].update(text="A broken line without a stop"),
    lambda l, c: l[-1]["spans"][0].pop("size"),
])
def test_unsafe_join_returns_control_to_the_regular_converter(change):
    lines, caps = _fixture()
    change(lines, caps)
    assert caption_flow(lines, caps) is None


def test_variable_and_prose_reference_stay_outside_the_caption():
    body = "A L > 1 is disfavoured by the observations in the full sample."
    mention = "Fig.5, combining the two measures can change that result."
    md = "\n\n".join(["<!-- kb_page: 8 -->", "![Figure 5](./assets/page_8_fig_1.png)",
                      "**Figure 5.** A distribution by type.", body, mention])
    out = postprocess_markdown(md)
    assert out.count("**Figure 5.**") == 1 and "\n\n" + body in out
    assert "\n\nFigure 5, combining the two measures can change that result." in out
    assert _looks_like_body_figure_reference_sentence(mention)
    for caption in ("Figure 5. Combining results.", "Figure 5, Comparison of trials.", "Table 8, continued"):
        assert not _looks_like_body_figure_reference_sentence(caption)


def _prose_condition():
    return [
        _line(_span("Under the condition X", 20, 35, width=100), _span("low", 120, 36.6, 7)),
        _line(_span(">", 134, 35, width=6), _span(" 0, the observations imply", 140, 35)),
        _line(_span("the further limit X", 20, 46, width=90), _span("low", 110, 47.5, 7),
              _span(" < 0.8 at 95 %.", 120, 46)),
    ]


def test_split_condition_and_result_use_same_printed_subscript():
    rows = _prose_condition()
    before = deepcopy(rows)
    condition, limit = joined_comparisons(rows)
    assert rows == before and all(r["verified_prose"] for r in (condition, limit))
    assert condition["printed_comparison"] == "Under the condition $X_{low}$ > 0, the observations imply"
    assert limit["printed_comparison"] == "the further limit $X_{low}$ < 0.8 at 95 %."
    assert condition["bbox"][0] == rows[0]["bbox"][0] and condition["bbox"][2] == rows[1]["bbox"][2]


@pytest.mark.parametrize("change", [
    lambda rows: rows[0]["spans"][-1].update(size=5),
    lambda rows: rows[1]["spans"][0].update(text="="),
    lambda rows: rows[1]["spans"][0].update(origin=(134, 40)),
    lambda rows: rows[1]["spans"][1].update(text=" ? is not known."),
    lambda rows: rows[1]["spans"][1].update(text=" 0, but � dropped"),
    lambda rows: rows[1].update(dir=(0, -1)),
    lambda rows: rows[1]["spans"][0].update(bbox=(168, 28, 174, 37)),
])
def test_do_not_complete_a_condition_across_missing_or_misaligned_text(change):
    rows = _prose_condition()
    change(rows)
    assert joined_comparisons(rows) is rows


def test_a_short_axis_label_needs_a_plot_and_a_wrapped_word_needs_adjacent_prose():
    rect, other = fitz.Rect(20, 45, 155, 55), fitz.Rect(20, 56, 155, 66)
    rows = [(rect, "x"), (other, "Figure 2. First line"), (other, "second"), (other, "third.")]
    assert caption_offset(rows, [SimpleNamespace(clip=rect)]) == 1
    assert caption_offset(rows, [SimpleNamespace(clip=other)]) == 0
    assert caption_offset([(rect, "Earlier body text"), *rows[1:]], [SimpleNamespace(clip=rect)]) == 0
    first = rect, "We find that this new experi-"
    second = other, "mental parameter can also describe the effect."
    assert wraps_prose(first, second)
    assert not wraps_prose((rect, "See Fig. 2 for this experi-"), second)
    assert not wraps_prose(first, (other + (4, 0, 4, 0), second[1]))
    assert not wraps_prose(first, (other, "A different paragraph."))


def test_a_cid_that_looks_like_a_capital_letter_requires_exact_font_and_origin(monkeypatch):
    lines, caps = _fixture()
    mark = dict(_span("P", 20, 34, width=8), font="txex")
    lines[2:4] = [_line(mark, _span(" x", 28, 34, width=10), _span("k", 38, 42.5, 7),
                        _span(" across the three sites.", 42, 41))]
    assert caption_flow(lines, caps) is None
    module = "kb.converter.printed_caption_flow.inline_sums"
    monkeypatch.setattr(module, lambda *_: {("txex", 20, 35)})
    assert caption_flow(lines, caps, page=object()) is None
    monkeypatch.setattr(module, lambda *_: {("txex", 20, 34)})
    result = caption_flow(lines, caps, page=object())
    assert result.rows[1][1] == r"$\sum$ $x_{k}$ across the three sites."
    mark["font"] = "Times"
    assert caption_flow(lines, caps, page=object()) is None


def test_the_rest_of_a_line_after_a_stacked_subscript_stays_inside_the_caption():
    lines, caps = _fixture()
    tail = lines[3]["spans"].pop()
    tail.update(origin=(145, 41), bbox=(145, 34, 233, 43))
    lines.insert(4, _line(tail))
    assert caption_flow(lines, caps).rows[1][1].endswith("$r^{ref}_{src}$ at three different sites.")
    tail["origin"] = 145, 52
    assert caption_flow(lines, caps) is None


def test_paired_indices_and_equality_on_the_same_prose_baseline():
    from kb.converter.inline_math_prose import InlineProse

    lines, _ = _fixture()
    lines[3]["spans"] = lines[3]["spans"][:1]
    lines[3] = _line(*lines[3]["spans"])
    lines[4] = _line(_span("= 0 is the expected limit.", 146, 41))
    original = deepcopy(lines[2:])
    joined = InlineProse(None).rows(lines[2:])
    assert len(joined) == 1 and lines[2:] == original
    assert joined[0]["printed_comparison"].endswith("$r^{ref}_{src}$ = 0 is the expected limit.")
    lines[4] = _line(_span("= 0 in a different column.", 240, 41))
    assert InlineProse(None).rows(lines[2:]) == lines[2:]


def test_only_verified_operators_replace_a_literal_letter_and_overprinted_relation(monkeypatch):
    from kb.converter.inline_math_prose import InlineProse

    row = _line(_span("We observed a limit of ", 12, 50, width=96),
                _span("P", 108, 43.2, width=8), _span("m", 117, 50, width=6), _span("ν", 123, 51.5, 7),
                _span(">", 128, 48.4, width=6), _span("∼", 128, 51.6, width=6), _span("0.12 eV.", 137, 50))
    for s in row["spans"]:
        s["font"] = "txex" if s["text"] == "P" else "Other"
    rows = [row, _line(_span("A later remark.", 12, 64))]
    original = deepcopy(rows)
    raw = deepcopy(row)
    for s in raw["spans"]:
        s["chars"] = [dict(c=c, origin=s["origin"], bbox=s["bbox"]) for c in s.pop("text")]
    monkeypatch.setattr("kb.converter.inline_math_prose.get_pdf_text",
                        lambda *a, **kw: {"blocks": [{"lines": [raw]}]})
    proof = [("P", ("txex", 108, 43.2), "summationtext")]
    monkeypatch.setattr("kb.converter.inline_math_prose._named_glyphs", lambda *a: proof)
    fixed = InlineProse(None).rows(rows)
    assert fixed[0]["printed_comparison"] == r"We observed a limit of $\sum$ $m_{\nu}$ $\gtrsim$ 0.12 eV."
    assert rows == original
    s = raw["spans"][5]["chars"][0]
    s["origin"] = (128, 48.4)
    assert InlineProse(None).rows(rows) == rows
    s["origin"] = (128, 51.6)
    proof[0] = ("P", ("txex", 108, 43.2), "P")
    assert InlineProse(None).rows(rows) == rows
    proof[0] = ("P", ("txex", 108, 53.2), "summationtext")
    assert InlineProse(None).rows(rows) == rows


def test_complete_prose_aside_keeps_two_inline_variables_and_a_following_clause():
    from kb.converter.inline_math_prose import InlineProse

    first = _line(_span("(after fitting the values x", 20, 56, width=114), _span("a", 134, 58, 7),
                  _span(" and y", 137, 56, width=25), _span("b", 162, 58, 7),
                  _span("), the variability", 165, 56))
    rows = [first, _line(_span("was lower.", 20, 68))]
    original = deepcopy(rows)
    result = InlineProse(None).rows(rows)
    assert result[0]["printed_comparison"] == "(after fitting the values $x_{a}$ and $y_{b}$), the variability"
    assert rows == original
    first["spans"][-1]["text"] = ")"
    assert InlineProse(None).rows(rows) == rows
    first["spans"][-1]["text"] = "), the variability"
    first["spans"][3]["size"] = 10
    assert InlineProse(None).rows(rows) == rows


def test_an_inline_exponential_parameter_does_not_break_up_the_panel_description():
    from kb.converter.inline_math_prose import InlineProse

    sentence = "The comparative curves for the channel use ν = 2e−4 throughout the simulation."
    rows = [_line(_span("Left: mean speed; Right: loss.", 10, 36)),
            _line(_span(sentence, 10, 49)), _line(_span("The legend uses a shared scale.", 10, 62))]
    saved = deepcopy(rows)
    actual = InlineProse(None).rows(rows)
    assert actual[1]["verified_prose"] and actual[1]["printed_comparison"] == sentence
    assert rows == saved
    for text in ("ν = 2e−4", "The printed relation is ν = 2e−4 (7)", sentence.replace("−4", "−"),
                 sentence.replace("ν", "$u_1$"), sentence.replace("2e−4", "2e−4 + 3e−2")):
        broken = [rows[0], _line(_span(text, 10, 49))]
        assert InlineProse(None).rows(broken) == broken


@pytest.mark.parametrize("tail", [
    "2e−3. Another", "2e−3; the following table shows", "2e−3, 2e−4, 2e−5, decreasing over time.",
    "2e−3 and 8% loss with coefficient α = 2e−4.", "2e−3, using N = 10000 training samples.",
])
def test_a_scientific_setting_in_a_sentence_preserves_signs_and_adjacent_fields(tail):
    from kb.converter.inline_math_prose import InlineProse

    prefix = "We set a small coefficient α = "
    spans = [_span(prefix, 20, 64, width=145), _span(tail[:2], 165, 64, width=9),
             _span(tail[2], 174, 64, width=4), _span(tail[3:], 178, 64)]
    item = _line(*spans)
    rows = [item, _line(_span("The remaining text continues.", 20, 76))]
    assert InlineProse(None).rows(rows)[0]["printed_comparison"] == prefix + tail
    spans[2]["origin"] = (174, 59)
    assert InlineProse(None).rows(rows) == rows


@pytest.mark.parametrize("tail", [
    "2e−. Another", "2e−3 + 2e−4 in all runs.", "2e−3. (5b)", "2e−3, N = k + 1 in training.",
    "2e−3, 2e−, 2e−5, decreasing over time.", "2e−3.4 has no exponent.", "2 e−3 in the paper.",
])
def test_a_partial_value_or_other_expression_cannot_validate_a_prose_run(tail):
    from kb.converter.inline_math_prose import InlineProse

    rows = [_line(_span("The reported value for α = " + tail, 20, 64)), _line(_span("The text continues.", 20, 76))]
    assert InlineProse(None).rows(rows) == rows


@pytest.mark.parametrize("stamp", ["2021-07-10_00:12:00", "2022-03-15T08:32Z"])
def test_prose_timestamps_are_not_subscripts_or_subtraction(stamp):
    from kb.converter.inline_math_prose import InlineProse

    left = _span("The first time stamp was", 10, 48, width=108)
    middle = _span(" " + stamp, 118, 48, width=90)
    right = _span(" and the second was later.", 208, 48)
    rows = [_line(_span("The records begin here.", 10, 36)), _line(left, middle, right)]
    original = deepcopy(rows)
    result = InlineProse(None).rows(rows)
    assert result[1]["verified_prose"]
    assert result[1]["printed_comparison"] == f"The first time stamp was {stamp} and the second was later."
    assert rows == original
    for value in (_span(" " + stamp, 118, 45), _span(" " + stamp, 118, 48, 7),
                  _span(" " + stamp, 200, 48), _span(" 2021-07-10_00:", 118, 48),
                  _span(" x_0 = " + stamp, 118, 48)):
        broken = [rows[0], _line(left, value, right)]
        assert InlineProse(None).rows(broken) == broken
    isolated = [rows[0], _line(middle)]
    assert InlineProse(None).rows(isolated) == isolated
