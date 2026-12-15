from __future__ import annotations

import pytest

from kb.converter.page_line_classification import contains_prose_assignment
from kb.converter.pdf_numeric_spans import assigned_subscripts, line_text
from kb.converter.post_math_rules import _restore_inline_math_connector_boundaries
from kb.converter.post_processing import postprocess_markdown
from kb.pdf_passage_layout import PassageLayout


def _span(value, left, right, *, size=10, baseline=30, face="CMR10", flags=0):
    return dict(text=value, bbox=(left, baseline-size, right, baseline+1),
                origin=(left, baseline), size=size, font=face, flags=flags)


def _runs():
    return [
        _span("We measured the first component of the system at", 0, 120, face="Roman"),
        _span(" b", 120, 128, face="CMMI10"),
        _span("min", 128, 138, size=7, baseline=31.5),
        _span(",i", 138, 144, size=7, baseline=31.5, face="CMMI7"),
        _span(" = 24", 144, 162),
        _span("h", 162, 167, size=7, baseline=26.4, face="CMMI7", flags=1),
        _span(" samples per group.", 167, 240, face="Roman"),
    ]


def _locate(spans, quote):
    layout = PassageLayout()
    values = [a["text"] for a in spans]
    layout.record(spans, values, 0)
    return list(layout.ranges("".join(values), quote, set()))


def _render(spans):
    return " ".join(line_text(spans, prose=True).split())


def test_geometry_is_required_in_both_prose_extraction_and_page_lookup():
    runs = _runs()
    quote = _render(runs)
    assert "at $b_{min,i}$ = $24^{h}$ samples" in quote
    assert "$b_" not in line_text(runs) and "$24" not in line_text(runs)
    assert _locate(runs, quote) == [(0, sum(len(r["text"]) for r in runs))]
    for changed in (quote.replace("min,i", "min"), quote.replace(",i}", "},i"), quote.replace("^{h}", "h"),
                    quote.replace("24", "42"), quote.replace("min,i", "MIN,i")):
        assert not _locate(runs, changed)


@pytest.mark.parametrize("index,change", [
    (1, {"font": "Body"}), (1, {"text": " basis"}), (1, {"flags": 1}), (2, {"size": 10}),
    (2, {"origin": (128, 30)}), (2, {"origin": (128, 27)}), (2, {"bbox": (130, 23, 138, 32)}),
    (3, {"flags": 1}), (3, {"text": "+i"}), (3, {"text": ", i"}), (3, {"origin": (138, 33)}),
    (4, {"size": 7}), (4, {"text": " is 24"}), (4, {"text": " = 24th"}), (4, {"origin": (144, 33)}),
    (4, {"chars": [{"c": " "}, {"c": "=", "origin": (145, 31.5)}]}),
])
def test_unconfirmed_or_detached_subscripts_never_validate_a_formatted_quote(index, change):
    runs = _runs()
    quote = _render(runs)
    runs[index].update(change)
    assert "_{" not in _render(runs)
    assert not _locate(runs, quote)


@pytest.mark.parametrize("change", [
    {"font": "Roman"}, {"origin": (162, 30)}, {"flags": 0}, {"size": 10}, {"text": "hm"},
    {"bbox": (166, 20, 171, 28)}, {"origin": (162, 31.5)},
])
def test_a_footnote_or_adjacent_letter_does_not_prove_a_power(change):
    runs = _runs()
    quote = _render(runs)
    runs[5].update(change)
    assert "24^" not in _render(runs)
    assert not _locate(runs, quote)


def test_a_chain_requires_a_confirmed_value_at_the_end():
    runs = _runs()
    runs[4:] = [
        _span(" =", 144, 150),
        _span(" r", 150, 156, face="CMMI10"),
        _span("2", 156, 160, size=7, baseline=31.5),
        _span(" = 23", 160, 175),
        _span(" observations.", 175, 245),
    ]
    text = _render(runs)
    assert "at $b_{min,i}$ = $r_{2}$ = 23" in text
    assert _locate(runs, text)
    runs[-2]["text"] = " = x"
    assert not assigned_subscripts(runs, [r["text"] for r in runs])


def test_assignment_inside_a_sentence_stays_prose_but_a_standalone_formula_does_not():
    runs = _runs()
    del runs[5]
    runs[-1]["bbox"] = (162, 20, 245, 31)
    assert contains_prose_assignment(line_text(runs), runs)
    assert not contains_prose_assignment(line_text(runs[1:-1]), runs[1:-1])
    runs[2]["size"] = 10
    assert not contains_prose_assignment(line_text(runs), runs)


def test_prose_between_balanced_math_spans_never_loses_a_dollar():
    for word in ("and", "or"):
        src = f"We used $a_{{i}}$ = 4 for the first condition {word} $b_{{min,j}}$ = 16 for the second."
        assert postprocess_markdown(postprocess_markdown(src)).strip() == src
        escaped = r"The total was \$5. " + src
        assert _restore_inline_math_connector_boundaries(escaped) == escaped
    assert _restore_inline_math_connector_boundaries("$x_i and$y_i$") == "$x_i$ and $y_i$"
