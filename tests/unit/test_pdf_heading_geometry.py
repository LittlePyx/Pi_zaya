from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from kb.converter.pdf_heading_evidence import heading_repairs


def _span(text, x, y, *, size=10, font="Body", length=None):
    right = x + (length or (len(text) * size * .5))
    return dict(text=text, font=font, size=size, origin=(x, y), bbox=(x, y-size, right, y))


def _row(*spans, direction=(1, 0)):
    x = min(s["bbox"][0] for s in spans)
    y = min(s["bbox"][1] for s in spans)
    r = max(s["bbox"][2] for s in spans)
    b = max(s["bbox"][3] for s in spans)
    return dict(spans=list(spans), bbox=(x, y, r, b), dir=direction)


def _panel(lines, offset):
    result = deepcopy(lines)
    for line in result:
        x, top, end, bottom = line["bbox"]
        line["bbox"] = (x+offset, top, end+offset, bottom)
        for s in line["spans"]:
            x, top, end, bottom = s["bbox"]
            s["bbox"] = (x+offset, top, end+offset, bottom)
            s["origin"] = (x+offset, s["origin"][1])
    return result


def _line(*args, **kw):
    return _row(_span(*args, **kw))


class _Doc(list):
    def get_toc(self):
        return self.outline


def _reason(blocks, title, *, intro="", after="", bars=(), bookmark=False):
    raw = {"blocks": [{"lines": rows} for rows in blocks]}
    drawings = [{"type": "s", "rect": SimpleNamespace(
        x0=x, x1=x+w, y0=y, height=0, width=w,
    )} for x, y, w in bars]
    doc = _Doc([SimpleNamespace(get_text=lambda *a, **kw: raw, get_drawings=lambda: drawings,
                                rect=SimpleNamespace(height=800))])
    doc.outline = [[2, title, 1]] if bookmark else []
    text = f"<!-- kb_page: 1 -->\n{intro}\n## {title}\n{after}\n"
    changes = heading_repairs(text, doc)
    assert changes.apply(text) == (text.replace("## ", "") if changes.demotions else text)
    return list(changes.demotions.values())


_CAP = "**Figure 4.** Comparison"
_PRINTED = [_line("Fig. 4. Comparison", 25, 315)]
_TICKS = [_line(str(i), 40, 200 - i * 15, size=6) for i in range(5)]


def test_plot_axis_checks_caption_spacing_and_every_occurrence():
    ticks = [_line(str(i), 60 + i * 40, 209, size=6) for i in range(3)]
    label = _line("Model age", 87, 219, size=7)
    title = "0 1 2 Model age"
    blocks = [_TICKS, ticks + [label], _PRINTED]
    assert _reason(blocks, title, after=_CAP) == ["chart"]
    assert not _reason(blocks, title, after=_CAP, bookmark=True)
    assert not _reason(blocks, title, after="**Figure 5.** Comparison")
    assert not _reason(blocks + [[_line("See " + title, 50, 333)]], title, after=_CAP)
    assert not _reason([_TICKS, ticks, [label], _PRINTED], title, after=_CAP)
    assert not _reason([_TICKS, [*ticks[:2], _line("2", 174, 209, size=6), label], _PRINTED],
                       title, after=_CAP)


def test_bottom_left_corner_and_repeated_tick_with_range():
    parts = [_line("5", 65, 209, size=6), _line("8", 100, 209, size=6), _TICKS[0]]
    parts[-1] = _line("0", 55, 200, size=6)
    tail = [_line(str(i), 55, 200 - i * 15, size=6) for i in range(1, 5)]
    assert _reason([parts, tail, _PRINTED], "5 8 0", after=_CAP) == ["chart"]
    assert not _reason([parts, _TICKS, _PRINTED], "5 8 0", after=_CAP)
    panel = [_TICKS[:-1], [_TICKS[-1], _line("2-7", 48, 143, size=5)]]
    assert _reason([*panel, *[_panel(block, 150) for block in panel], _PRINTED], "4 2-7", after=_CAP) == ["chart"]
    assert not _reason([*panel, *panel, _PRINTED], "4 2-7", after=_CAP)
    assert not _reason([*panel, _PRINTED], "4 2-7", after=_CAP)


def test_repeated_vertical_labels_and_paired_legend_require_nearby_ticks():
    rotated = _row(_span("P/Pmin", 32, 150, size=6, length=6), direction=(0, -1))
    panels = [_TICKS, [rotated], _panel(_TICKS, 150), _panel([rotated], 150), _PRINTED]
    assert _reason(panels, "P / P min", after=_CAP) == ["chart"]
    mixed = deepcopy(panels)
    mixed[3][0]["dir"] = (1, 0)
    assert not _reason(mixed, "P / P min", after=_CAP)
    legends = [[_line("Alpha", x, 130, size=7), _line("Beta", x, 141, size=7)] for x in [80, 210, 340]]
    assert _reason([_TICKS, *legends, _PRINTED], "Alpha Beta", after=_CAP) == ["chart"]
    assert not _reason([*legends, _PRINTED], "Alpha Beta", after=_CAP)
    assert not _reason([_TICKS, *legends[:2], _PRINTED], "Alpha Beta", after=_CAP)


def test_denominator_and_next_numerator_need_both_fraction_bars():
    lines = [_line("7", 64, 90),
             _row(_span("8", 64, 104), _span(",", 70, 97), _span(" 3", 72, 97)),
             _line("4", 77, 104)]
    bars = [(64, 95, 5), (77, 95, 5)]
    assert _reason([lines], "8 , 3", bars=bars) == ["equation"]
    assert not _reason([lines], "8 , 3", bars=bars[:1])
    assert not _reason([lines], "8 , 3", bars=[bars[0], (77, 96, 5)])
    assert not _reason([lines, [_line("8 , 3", 15, 400)]], "8 , 3", bars=bars)


@pytest.mark.parametrize("font", ["CMEX10", "txex"])
def test_integral_extension_needs_lower_limit_and_adjacent_display(font):
    upper = _row(_span("Z", 50, 100, font=font), _span("x", 55, 100, size=7),
                 _span("end", 59, 102, size=5))
    limits = [_line("f(x) =", 18, 113), upper, _line("0", 55, 122, size=7)]
    display = "$$\nf(x)\n$$"
    assert _reason([limits], "Z x end", after=display) == ["equation"]
    assert not _reason([limits], "Z x end")
    assert not _reason([limits[:-1]], "Z x end", after=display)
    upper["spans"][0]["font"] = "Serif"
    assert not _reason([limits], "Z x end", after=display)


def test_centered_underbrace_checks_placement_and_closing_delimiter():
    brace = _line("| {z }", 100, 330, font="txexs", length=120)
    note = _line("2 ...N terms", 130, 342, size=7, length=60)
    close = _line(")", 220, 322)
    lines = [brace, note, close]
    assert _reason([lines], "2 ...N terms", intro="| {z }") == ["equation"]
    assert not _reason([lines], "2 ...N terms", intro="text")
    assert not _reason([lines[:-1]], "2 ...N terms", intro="| {z }")


def test_body_continuation_needs_matching_following_line_and_type():
    title = "A late change in the training set was observed, but is"
    following = "unlikely to affect the result."
    rows = [_line(title, 60, 60), _line(following, 60, 72)]
    assert _reason([rows], title, after=following) == ["continuation"]
    assert not _reason([rows], title, after="unlikely to have the same result.")
    assert not _reason([rows[:1], rows[1:]], title, after=following)
    rows[1]["spans"][0]["font"] = "SmallCaps"
    assert not _reason([rows], title, after=following)


def test_mention_of_next_table_needs_exact_physical_caption_number():
    title = "A summary was given in Table 7."
    rows = [_line(title, 60, 60), _line("Table 7: Summary", 60, 88)]
    assert _reason([rows], title, after="**Table 7.** Summary") == ["continuation"]
    assert not _reason([rows], title, after="**Table 8.** Summary")
    assert not _reason([rows[:1]], title, after="**Table 7.** Summary")


def test_formula_range_requires_an_aligned_equation_and_own_number():
    title = "3 ≤ i < L, where"
    rows = [_line("r = x", 40, 210), _line(title, 135, 210), _line("(35)", 290, 210)]
    assert _reason([rows], title, after="(35)") == ["equation_tail"]
    assert not _reason([rows], title, after="(36)")
    assert not _reason([rows[1:]], title, after="(35)")
    assert not _reason([rows[:-1], rows[-1:]], title, after="(35)")


def test_numbered_definitions_need_a_second_item_in_the_source_and_both_equation_tags():
    title = r"1. α(x): an implicit definition of \Omega"
    printed = title.replace(r"\Omega", "Ω")
    rows = [_line("as follows:", 40, 100), _line(printed + ",", 41, 121),
            _line("(12)", 220, 150), _line("2. β(x): a second quantity", 41, 171), _line("(13)", 220, 200)]
    after = "$$\nx = y \\tag{12}\n$$\n2. beta(x): a second quantity\n$$\nx = z \\tag{13}\n$$"
    assert _reason([rows], title, after=after) == ["list_step"]
    assert not _reason([rows], title, after=after.replace("13", "14"))
    assert not _reason([rows], title, after=after.replace("beta", "rho"))
    assert not _reason([rows], title, after=after, bookmark=True)
    assert not _reason([rows[1:]], title, after=after)
    assert not _reason([rows], title.replace(r"\Omega", r"\Unknown"), after=after)
    rows[-1] = _line("(15)", 220, 200)
    assert not _reason([rows], title, after=after)


def test_initial_superscript_needs_both_the_derivative_and_following_body():
    title = "T . We compute the value from the original parameter."
    rows = [_line("∂x", 142, 135, size=7),
            _row(_span("T", 150, 125, size=7), _span(". We compute the value from the", 155, 130)),
            _line("original parameter.", 42, 141)]
    assert _reason([rows], title, after="$$\ny=x\n$$") == ["equation"]
    assert not _reason([rows], title)
    rows[0] = _line("bx", 142, 135, size=7)
    assert not _reason([rows], title, after="$$\ny=x\n$$")


def test_radical_must_touch_a_variable_with_stacked_indices():
    title = "C 2 8 + D 2 8 ) observed during the evaluation."
    root = _line("p", 80, 91, font="CMEX10", length=10.001)
    rows = [_row(_span("C", 90, 100), _span("2", 95, 97, size=7)),
            _row(_span("8", 95, 103, size=7), _span("+ D", 100, 100), _span("2", 115, 97, size=7)),
            _row(_span("8", 115, 103, size=7), _span(") observed during the evaluation.", 120, 100))]
    tail = [_line("15", 320, 148)]
    assert _reason([[root], rows, tail], title) == ["equation"]
    assert not _reason([[_line("p", 80, 91, length=10)], rows, tail], title)
    assert not _reason([[_line("p", 60, 91, font="CMEX10", length=10)], rows, tail], title)
    rows[1]["spans"][0]["origin"] = (95, 97)
    assert not _reason([[root], rows, tail], title)
