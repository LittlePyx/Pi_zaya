from __future__ import annotations

import fitz
import pytest

from kb.pdf_passage_geometry import passage_geometry
from kb.pdf_passage_layout import PassageLayout


def _page_with_runs(monkeypatch, rows):
    """Make a real PDF line, then split its font spans at known character positions."""
    doc = fitz.open()
    page = doc.new_page(width=620)
    for i, parts in enumerate(rows):
        page.insert_text((25, 45 + 20 * i), "".join(parts), fontsize=10)
    data = page.get_text("rawdict")
    lines = [line for block in data["blocks"] for line in block["lines"]]
    assert len(lines) == len(rows)
    for line, parts in zip(lines, rows):
        span, = line["spans"]
        chars = span["chars"]
        line["spans"] = []
        pos = 0
        for part in parts:
            run = chars[pos:pos + len(part)]
            assert "".join(c["c"] for c in run) == part
            rect = fitz.Rect(run[0]["bbox"]) | fitz.Rect(run[-1]["bbox"])
            line["spans"].append(dict(span, chars=run, bbox=tuple(rect), origin=run[0]["origin"]))
            pos += len(part)
    monkeypatch.setattr(page, "get_text", lambda *args, **kwargs: data)
    return doc, page, lines


def test_only_spaces_at_real_span_boundaries_with_matching_punctuation(monkeypatch):
    doc, page, lines = _page_with_runs(monkeypatch, [["Measurements (", "A1", ") were -3.75 mV."]])
    with doc:
        quote = "Measurements ( A1 ) were -3.75 mV."
        kind, boxes = passage_geometry(page, quote)
        assert kind == "passage" and boxes
        for invalid in (quote.replace("A1", "A 1"), quote.replace("-", ""), quote.replace(".75", "75"),
                        quote.replace("mV", "mv"), quote.replace("were ", "were")):
            assert passage_geometry(page, invalid) == ("none", [])
        lines[0]["spans"][1]["bbox"] = (501, 20, 514, 31)
        assert passage_geometry(page, quote) == ("none", [])


@pytest.mark.parametrize(("parts", "query"), [
    (["Measured value was 12", "3 mW."], "Measured value was 12 3 mW."),
    (["Measured value was 12", ".3 mW."], "Measured value was 12 .3 mW."),
    (["Measured value was 12.", "3 mW."], "Measured value was 12. 3 mW."),
    (["Measured value was 12 3 mW."], "Measured value was 123 mW."),
    (["Measured value was 12", "3 mW."], "Measured value was 12"),
    (["Measurement: 10", "-3", " mW."], "Measurement: $10^{-3}$ mW."),
])
def test_layout_match_preserves_digits_decimal_points_and_signs(monkeypatch, parts, query):
    doc, page, _ = _page_with_runs(monkeypatch, [parts])
    with doc:
        assert passage_geometry(page, query) == ("none", [])


def test_a_literal_and_a_font_boundary_match_are_ambiguous(monkeypatch):
    quote = "Response from detector ( A ) at 50 Hz."
    doc, page, _ = _page_with_runs(monkeypatch, [[quote], ["Response from detector (", "A", ") at 50 Hz."]])
    with doc:
        assert passage_geometry(page, quote) == ("ambiguous", [])


def test_only_proven_raised_runs_can_match_converted_powers(monkeypatch):
    doc, page, lines = _page_with_runs(monkeypatch, [["Error was 10", "-4", " for 10", "-5", " seconds."]])
    with doc:
        quote = "Error was $10^{-4}$ for $10^{-5}$ seconds."
        assert passage_geometry(page, quote) == ("none", [])
        for i in (1, 3):
            run = lines[0]["spans"][i]
            x, y = run["origin"]
            run.update(origin=(x, y - 4), size=7)
        assert passage_geometry(page, quote)[0] == "passage"
        assert passage_geometry(page, quote.replace("-5", "-4")) == ("none", [])
        assert passage_geometry(page, quote.replace("-5", "5")) == ("none", [])


def test_wraps_may_be_kept_and_rejoined_in_the_same_passage():
    text = "This fea-\nture was intro-\nduced at 32 Hz."
    skip = {i + j for i in range(len(text)) if text.startswith("-\n", i) for j in (0, 1)}
    layout = PassageLayout()
    for q in ("This feature was intro- duced at 32 Hz.", "This fea- ture was introduced at 32 Hz."):
        assert list(layout.ranges(text, q, skip)) == [(0, len(text))]
    for q in ("This fea ture was introduced at 32 Hz.", "This feature was introdu- ced at 32 Hz."):
        assert not list(layout.ranges(text, q, skip))


def test_repetitive_compact_text_never_guesses_one_location(monkeypatch):
    from kb import pdf_passage_layout

    doc, page, _ = _page_with_runs(monkeypatch, [["a" * 70]])
    with doc:
        monkeypatch.setattr(pdf_passage_layout, "_MAX_COMPARISONS", 60)
        assert passage_geometry(page, "a" * 16 + " a") == ("ambiguous", [])


def _place_second_cell(lines):
    # Move a real glyph run to the right of the first cell on its baseline.
    for span in lines[1]["spans"]:
        x, y = span["origin"]
        span["origin"] = (x + 140, y - 20)
        for item in [span, *span["chars"]]:
            x0, y0, x1, y1 = item["bbox"]
            item["bbox"] = (x0 + 140, y0 - 20, x1 + 140, y1 - 20)


def test_table_accent_must_overlap_the_exact_letter_from_above(monkeypatch):
    doc, page, lines = _page_with_runs(monkeypatch, [["Run 0.42%"], ["O(", "~", "L", ")"]])
    with doc:
        _place_second_cell(lines)
        _, mark, base, _ = lines[1]["spans"]
        mark["chars"][0]["c"] = "˜"
        query = "| Run 0.42% | O(L\u0303) |"
        # An adjacent operator, even a raised one, is not an accent.
        x, y = base["origin"]
        mark["origin"] = (x, y - 2)
        assert passage_geometry(page, query) == ("none", [])
        a, b, c, d = base["bbox"]
        bbox = (a, b - 2, c, d - 2)
        mark["bbox"] = mark["chars"][0]["bbox"] = bbox
        kind, boxes = passage_geometry(page, query)
        assert kind == "passage" and len(boxes) == 2
        for wrong in (query.replace("L", "K"), query.replace("\u0303", ""), query.replace("42", "47")):
            assert passage_geometry(page, wrong) == ("none", [])
        for shift in (0, 2, -14):
            mark["origin"] = (x, y + shift)
            assert passage_geometry(page, query) == ("none", [])


def test_table_requires_the_printed_baseline_in_each_script_and_exponent(monkeypatch):
    doc, page, lines = _page_with_runs(monkeypatch, [["Trial t", "1"], ["3 x 10", "-4"]])
    with doc:
        _place_second_cell(lines)
        query = "| Trial t ${}_{1}$ | 3 x $10^{-4}$ |"
        assert passage_geometry(page, query) == ("none", [])
        for index, offset in [(0, 3), (1, -4)]:
            span = lines[index]["spans"][1]
            x, y = span["origin"]
            span.update(origin=(x, y + offset), size=7)
        kind, boxes = passage_geometry(page, query)
        assert kind == "passage" and len(boxes) == 2
        for broken in (query.replace("_", "^"), query.replace("-4", "4"), query.replace("_{1}", "_{2}")):
            assert passage_geometry(page, broken) == ("none", [])


def test_a_legacy_compacted_reference_requires_the_printed_exponent_and_same_figure(monkeypatch):
    from kb.converter.pdf_numeric_spans import line_text

    doc, page, lines = _page_with_runs(monkeypatch, [["The final rate was 6.2e", "-", "5 (Figure", " 3", "b)."]])
    with doc:
        runs = [dict(s, text="".join(c["c"] for c in s["chars"])) for s in lines[0]["spans"]]
        assert line_text(runs) == "The final rate was 6.2e-5 (Figure 3b)."
        legacy = "The final rate was 6.2e - 5(Figure3b)."
        assert passage_geometry(page, legacy)[0] == "passage"
        assert passage_geometry(page, legacy.replace("-", "−"))[0] == "passage"
        for value in (legacy.replace("-", "+"), legacy.replace("5(", "6("), legacy.replace("3b", "3a"),
                      legacy.replace("6.2", "62"), legacy.replace("Figure", "Table")):
            assert passage_geometry(page, value) == ("none", [])


def test_a_caption_must_match_its_exact_label_and_cannot_mask_ambiguity(monkeypatch):
    quote = "**Table 4.** Accuracy in the second cohort."
    printed = "Table 4: Accuracy in the second cohort."
    doc, page, _ = _page_with_runs(monkeypatch, [[printed]])
    with doc:
        assert passage_geometry(page, quote)[0] == "passage"
        for other in (quote.replace("4", "14"), quote.replace("Table", "Figure"), quote.replace("second", "first")):
            assert passage_geometry(page, other) == ("none", [])
    doc, page, _ = _page_with_runs(monkeypatch, [[printed], [printed.replace(":", ".")]])
    with doc:
        assert passage_geometry(page, quote) == ("ambiguous", [])


def test_equation_minus_cannot_become_a_scientific_exponent(monkeypatch):
    doc, page, _ = _page_with_runs(monkeypatch, [["The reported value was 6e - 5 (Figure 3b)."]])
    with doc:
        assert passage_geometry(page, "The reported value was 6e - 5(Figure3b).") == ("none", [])


def test_citation_spacing_and_labeled_cutoffs_keep_every_sign_and_identifier(monkeypatch):
    printed = "As reported [2, 8, 13], Alpha:<2019 and Beta:>2020 were evaluated."
    quote = "As reported [2,8,13], Alpha: < 2019 and Beta: > 2020 were evaluated."
    doc, page, _ = _page_with_runs(monkeypatch, [[printed]])
    with doc:
        assert passage_geometry(page, quote)[0] == "passage"
        for other in (quote.replace("8,13", "13,8"), quote.replace("> 2020", "< 2020"),
                      quote.replace("2019", "2018"), quote.replace(": < ", ": ")):
            assert passage_geometry(page, other) == ("none", [])
    doc, page, _ = _page_with_runs(monkeypatch, [[printed], [quote]])
    with doc:
        assert passage_geometry(page, quote) == ("ambiguous", [])
    for text, query in (("The batch size was 1, 024 samples.", "The batch size was 1,024 samples."),
                        ("The ratio was 0.51 for fitting.", "The ratio was 0.5 1 for fitting.")):
        doc, page, _ = _page_with_runs(monkeypatch, [[text]])
        with doc:
            assert passage_geometry(page, query) == ("none", [])


def test_a_leading_footnote_needs_the_raised_number_and_its_actual_note(monkeypatch):
    sentence = " This estimate changed in the next trial."
    doc, page, lines = _page_with_runs(monkeypatch, [
        ["The tolerance was 3e-5.", "2", sentence], ["2", "The input was fixed."],
    ])
    with doc:
        quote = "2" + sentence
        for marker in (lines[0]["spans"][1], lines[1]["spans"][0]):
            assert passage_geometry(page, quote) == ("none", [])
            x, y = marker["origin"]
            marker.update(origin=(x, y - 4), size=7, flags=1)
        kind, boxes = passage_geometry(page, quote)
        assert kind == "passage" and len(boxes) == 1
        assert boxes[0]["x"] == pytest.approx(lines[0]["spans"][1]["bbox"][0] / page.rect.width)
        assert passage_geometry(page, sentence.strip())[0] == "passage"
        for wrong in ("2", "3" + sentence, "3e-5.2" + sentence):
            assert passage_geometry(page, wrong) == ("none", [])
        lines[1]["spans"][0]["chars"][0]["c"] = "3"
        assert passage_geometry(page, quote) == ("none", [])


def _shift(span, shift):
    x, y = span["origin"]
    span.update(size=7, origin=(x, y + shift))
    for char in span["chars"]:
        x, y = char["origin"]
        char["origin"] = x, y + shift


def test_converted_measurement_needs_each_script_at_the_matching_occurrence(monkeypatch):
    quote = "The limit on $N_{eff}$ is 0.002 $Mpc^{-1}$."
    parts = ["The limit on N", "e", "ff", " is 0.002Mpc", "-", "1", "."]
    doc, page, lines = _page_with_runs(monkeypatch, [parts, parts])
    with doc:
        assert passage_geometry(page, quote) == ("none", [])
        for i in (1, 2):
            _shift(lines[0]["spans"][i], 2)
        for i in (4, 5):
            _shift(lines[1]["spans"][i], -3)
        assert passage_geometry(page, quote) == ("none", [])
        for i in (4, 5):
            _shift(lines[0]["spans"][i], -3)
        assert passage_geometry(page, quote)[0] == "passage"
        for old, new in [("_", "^"), ("eff", "e"), ("-1", "1"), ("-1", "+1"), ("Mpc", "mpc"),
                         ("0.002", "0.00 2"), ("0.002", "0.02"), ("^{-1}", "_{-1}")]:
            assert passage_geometry(page, quote.replace(old, new)) == ("none", [])
        for i in (1, 2):
            _shift(lines[1]["spans"][i], 2)
        assert passage_geometry(page, quote) == ("ambiguous", [])


def test_simultaneous_scripts_need_the_same_horizontal_origin(monkeypatch):
    quote = "The reference value $Q^{ABC}_{0}$ is zero."
    doc, page, lines = _page_with_runs(monkeypatch, [["The reference value Q", "ABC", "0", " is zero."]])
    with doc:
        _, upper, lower, _ = lines[0]["spans"]
        _shift(upper, -3)
        _shift(lower, 2)
        assert passage_geometry(page, quote) == ("none", [])
        lower["bbox"] = (upper["bbox"][0], *lower["bbox"][1:])
        lower["origin"] = (upper["origin"][0], lower["origin"][1])
        assert passage_geometry(page, quote)[0] == "passage"
        assert passage_geometry(page, quote.replace("^{ABC}_{0}", "_{ABC}^{0}")) == ("none", [])
        assert passage_geometry(page, quote.replace("_{0}$", "$0")) == ("none", [])


def test_letter_p_is_not_a_summation_without_the_font_program(monkeypatch):
    doc, page, _ = _page_with_runs(monkeypatch, [["A sum of P terms is uncertain."]])
    with doc:
        assert passage_geometry(page, r"A sum of $\sum$ terms is uncertain.") == ("none", [])
