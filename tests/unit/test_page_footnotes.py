from __future__ import annotations

from types import SimpleNamespace

import fitz
import pytest

from kb.converter.models import TextBlock
from kb.converter.page_footnotes import order_page_notes
from kb.converter.post_processing import postprocess_markdown


@pytest.fixture
def layout():
    rules = [fitz.Rect(42, 738, 144, 738), fitz.Rect(309, 698, 411, 698)]
    page = SimpleNamespace(rect=fitz.Rect(0, 0, 606, 840), get_drawings=lambda: [{"rect": r} for r in rules])
    body = TextBlock(text="The statement starts in the left column", bbox=(42, 300, 297, 733))
    start = TextBlock(text="29 Although the amplitude can", max_font_size=9, heading_level="[H1]",
                      bbox=(42, 741, 297, 760))
    number = TextBlock(text="36", max_font_size=9, bbox=(42, 782, 51, 791))
    rest = TextBlock(text="and ends in the right column.", bbox=(309, 300, 564, 688))
    continuation = TextBlock(text="decrease under the second condition, the response is stable.",
                             bbox=(309, 702, 564, 720), max_font_size=9)
    math = TextBlock(text="a = 0.02", is_math=True, bbox=(309, 721, 564, 760), max_font_size=9)
    spans = [{"text": "29", "origin": (56, 745), "size": 6}, {"text": "Although", "origin": (62, 748), "size": 9}]
    raw = [{"bbox": start.bbox, "lines": [{"spans": spans}]}, {"bbox": (309, 702, 564, 760)}]
    return page, [body, start, number, rest, continuation, math], raw, rules


def test_ruled_note_has_its_own_paragraph_after_both_columns(layout):
    page, blocks, raw, _ = layout
    result = order_page_notes(page, blocks, raw, 36)
    assert [result[i] for i in (0, 1, 3, 4, 5)] == [blocks[i] for i in (0, 3, 4, 5, 2)]
    assert result[2].heading_level is None and result[2].text == "**29** Although the amplitude can"
    assert result[2].bbox == blocks[1].bbox and blocks[1].heading_level == "[H1]"
    assert result[4] is blocks[5] and result[4].is_math
    processed = postprocess_markdown("\n\n".join(b.text for b in result))
    assert "**29** Although" in processed and "# 29" not in processed and "[29]" not in processed


@pytest.mark.parametrize("change", ["rule", "baseline", "separate", "different_size", "different_bottom"])
def test_keep_unproven_notes_separate(layout, change):
    page, blocks, raw, rules = layout
    if change == "rule":
        rules.pop()
    elif change == "baseline":
        raw[0]["lines"][0]["spans"][0]["origin"] = (56, 748)
    elif change == "separate":
        blocks[4].text = "30 Another footnote."
    elif change == "different_size":
        blocks[4].max_font_size = 11
    else:
        raw[1]["bbox"] = (309, 702, 564, 728)
    assert order_page_notes(page, blocks, raw, 36) == [*blocks[:2], *blocks[3:], blocks[2]]


def test_ambiguous_or_unrelated_numbers_do_not_move(layout):
    page, blocks, _, _ = layout
    assert order_page_notes(page, blocks, [], 35) == blocks
    blocks.append(TextBlock(text="A row label", bbox=(92, 781, 256, 791)))
    assert order_page_notes(page, blocks, [], 36) == blocks
