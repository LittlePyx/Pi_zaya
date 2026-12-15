"""Physical layout can change the meaning of an otherwise complete evidence group."""
from __future__ import annotations

from types import SimpleNamespace

import fitz
import pytest

from kb.converter.heuristics import _is_caption_like_text
from kb.converter.layout_analysis import _detect_column_split_x, sort_blocks_reading_order
from kb.converter.pdf_numeric_spans import line_text
from kb.converter.post_processing import postprocess_markdown
from kb.pdf_passage_geometry import passage_geometry


def _block(bbox, text="Ordinary prose in the same column. " * 6, caption=False):
    return SimpleNamespace(bbox=bbox, text=text, is_caption=caption)


@pytest.mark.parametrize("parts", [1, 2, 3, 5])
def test_footer_must_not_move_the_gutter_inside_a_paragraph(parts):
    left = _block((52, 51.06, 297, 351))
    continuation = _block((52, 352, 200, 374), "Last sentence.")
    step = 320 / parts
    right = [_block((315, 50.55 + i * step, 560, 50 + (i + 1) * step)) for i in range(parts)]
    figure = _block((84, 398, 550, 605), "![Figure 1](./assets/figure.png)")
    caption = _block((52, 643, 560, 718), "Figure 1. " * 20, True)
    footer = _block((286, 739, 326, 750), "101102-2")
    blocks = [footer, figure, *right, left, caption, continuation]
    assert _detect_column_split_x(blocks, 612) == 306
    assert sort_blocks_reading_order(blocks, 612) == [left, continuation, *right, figure, caption, footer]


def test_stacked_offsets_and_wide_headings_remain_in_visual_order():
    title = _block((50, 10, 560, 44))
    first = _block((315, 50, 560, 150))
    second = _block((52, 200, 297, 330))
    assert sort_blocks_reading_order([second, title, first], 612) == [title, first, second]
    assert _detect_column_split_x([title, _block((120, 55, 490, 655))], 612) is None


def _span(text, left, right, y=70, size=10, flags=0):
    return dict(text=text, bbox=(left, y - size, right, y), origin=(left, y), size=size, flags=flags)


def test_panel_number_joins_only_on_same_baseline_without_a_printed_gap():
    spans = [_span("Figure", 20, 46), _span(" 3", 46, 54), _span("c shows the result.", 54, 125)]
    text = line_text(spans)
    assert text == "Figure 3c shows the result."
    assert not _is_caption_like_text(text)
    assert postprocess_markdown(text).strip() == text
    for run in [_span("c shows", 57, 96), _span("c shows", 54, 96, y=67), _span(" c shows", 54, 96)]:
        assert "3c" not in line_text([*spans[:2], run])


@pytest.mark.parametrize("separator", ["-", "–", "—"])
def test_prose_panel_range_and_operator_are_not_part_of_caption_syntax(separator):
    text = f"Figure 2a{separator}c show how the product x * y varies."
    assert not _is_caption_like_text(text)
    assert postprocess_markdown(text).strip() == text
    damaged = text.replace("Figure 2a", "**Figure 2a.** ")
    assert postprocess_markdown(damaged).strip() == text
    assert postprocess_markdown("Figure 2a. Reference conditions.").strip() == "**Figure 2a.** Reference conditions."


def test_sentence_stop_and_superscript_are_not_a_decimal():
    spans = [_span("1e-1", 20, 41), _span(".", 41, 44)]
    assert line_text([*spans, _span("1", 44, 48, 66, 7, 1)]) == "1e-1. 1"
    assert line_text([_span("12", 20, 41), spans[1], _span("1", 44, 48)]) == "12.1"


def _run(page, x, y, value, size):
    page.insert_text((x, y), value, fontsize=size)
    return x + fitz.get_text_length(value, fontsize=size)


def test_confirmed_note_does_not_entail_an_extra_digit_in_a_passage():
    phrase = "Figure 3c shows a tolerance of 1e-1."
    legacy = phrase.replace("Figure 3c", "**Figure 3.** c")
    with fitz.open() as doc:
        page = doc.new_page()
        end = _run(page, 25, 60, phrase, 10)
        _run(page, end, 56.3, "1", 7)
        assert passage_geometry(page, phrase) == ("none", [])
        _run(page, _run(page, 25, 240, "2", 7), 244, "An unrelated note.", 10)
        assert passage_geometry(page, phrase) == ("none", [])
        _run(page, _run(page, 25, 260, "1", 7), 264, "Correction to earlier versions.", 10)
        state, boxes = passage_geometry(page, phrase)
        assert state == "passage" and len(boxes) == 1
        assert passage_geometry(page, legacy) == (state, boxes)
        for wrong in [phrase + "1", phrase.replace("1e-1", "1e-2"), legacy.replace("c shows", "d shows")]:
            assert passage_geometry(page, wrong) == ("none", [])


def test_an_actual_decimal_with_a_matching_note_elsewhere_is_not_truncated():
    value = "The reported value is 121.1"
    with fitz.open() as doc:
        page = doc.new_page()
        _run(page, 25, 60, value, 10)
        _run(page, _run(page, 25, 260, "1", 7), 264, "Correction to earlier versions.", 10)
        assert passage_geometry(page, value)[0] == "passage"
        assert passage_geometry(page, value[:-1]) == ("none", [])


def test_converted_panel_must_be_unique_including_competing_caption_readings():
    phrase = "Figure 3c shows the baseline."
    with fitz.open() as doc:
        page = doc.new_page()
        _run(page, 25, 60, phrase, 10)
        _run(page, 25, 115, phrase.replace("3c", "3: c"), 10)
        assert passage_geometry(page, phrase)[0] == "passage"
        assert passage_geometry(page, "**Figure 3.** c shows the baseline.") == ("ambiguous", [])
