from __future__ import annotations

from types import SimpleNamespace

import pytest

from kb.converter.page_corner_numbers import corner_number, document_corner_numbers, drop_corner_number


def _block(number, x, y=940):
    span = {"text": str(number), "size": 8.0, "font": "Body"}
    return {"bbox": (x, y, x + 12, y + 9), "lines": [{"spans": [span]}]}


def _page(number, x):
    body, footer = _block(number, x, 880), _block(number, x)
    return SimpleNamespace(
        rotation=0, rect=SimpleNamespace(width=600, height=1000),
        get_text=lambda *args, **kwargs: {"blocks": [body, footer]},
    )


def test_only_matching_numbered_block_in_repeated_outer_margin_can_be_removed():
    pages = [_page(i, 536 if i % 2 else 41) for i in range(1, 15)]
    styles = document_corner_numbers(pages)
    assert len(styles) == 2
    blocks = pages[7].get_text()["blocks"]
    position, style = corner_number(blocks, 600, 1000, 8)
    assert position == 1 and style in styles and blocks[0]["lines"][0]["spans"][0]["text"] == "8"
    assert not corner_number(blocks, 600, 1000, 7)
    blocks[1]["lines"][0]["spans"][0]["font"] = "Different"
    assert corner_number(blocks, 600, 1000, 8)[1] not in styles


def test_no_singletons_rare_corners_rotated_or_offset_numbering():
    assert not document_corner_numbers([_page(n, 545) for n in (1, 2)])
    assert not document_corner_numbers([_page(n + 2, 545) for n in range(1, 8)])
    pages = [_page(n, 470 + n * 6) for n in range(1, 13)]
    pages[:3] = [_page(i, 35) for i in range(1, 4)]
    assert not document_corner_numbers(pages)
    for page in pages:
        page.rotation = 90
    assert not document_corner_numbers(pages[:3])


@pytest.mark.parametrize("blocks", [
    [_block(9, 42, 912)], [_block(9, 264)], [_block(9, 42), _block(28, 89)],
    [_block(9, 42), _block("source", 26, 930)], [_block("9.", 532)],
    [_block(9, 42), _block("note", 250, 954)],
])
def test_nonterminal_rows_equations_and_nearby_notes_stay_in_prose(blocks):
    assert corner_number(blocks, 600, 1000, 9) is None


def test_final_filter_removes_just_the_matching_footer_after_layout_and_keeps_same_digit_elsewhere():
    pages = [_page(i, 42) for i in range(1, 10)]
    styles = document_corner_numbers(pages)
    raw = pages[7].get_text()["blocks"]
    flags = dict.fromkeys(("is_math", "is_table", "is_code", "is_caption"), False)

    def text(block, value="8", **extra):
        return SimpleNamespace(text=value, bbox=block["bbox"], **{**flags, **extra})

    keep = [text(raw[0]), text(raw[1], "8."), *(text(raw[1], **{key: True}) for key in flags)]
    blocks = [*keep, text(raw[1], " 8 ")]
    assert drop_corner_number(blocks, styles, raw, 600, 1000, 8) == keep
    assert drop_corner_number(blocks, frozenset(), raw, 600, 1000, 8) == blocks
    raw[1]["lines"][0]["spans"][0]["font"] = "Other"
    assert drop_corner_number(blocks, styles, raw, 600, 1000, 8) == blocks
    assert len(blocks) == len(keep) + 1
