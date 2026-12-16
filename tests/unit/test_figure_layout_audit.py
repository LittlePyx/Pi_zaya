"""The source check must see missing panels even on an unindexed page."""
from __future__ import annotations

from types import SimpleNamespace

import fitz
import pytest

from tools.research_qa.audit_figure_layouts import _coverage, _frames, _label, _photo, _roster


def test_ink_coverage_is_a_union_and_includes_pages_without_any_assets():
    with fitz.open() as doc:
        page = doc.new_page(width=320, height=240)
        frame = fitz.Rect(12, 20, 290, 182)
        left = fitz.Rect(12, 20, 146, 182)
        right = fitz.Rect(146, 20, 290, 182)
        for x in (34, 182):
            page.draw_rect((x, 40, x+12, 68), fill=(1, 0, 0))
        count = _coverage(page, frame, [])["pixels"]
        assert count > 0 and _coverage(page, frame, [])["missed"] == count
        assert _coverage(page, frame, [left, left])["missed"] == count // 2
        assert _coverage(page, frame, [right, right])["missed"] == count // 2
        assert _coverage(page, frame, [left, right])["missed"] == 0


def test_open_grid_strokes_and_nested_paths_do_not_enlarge_the_source_frame():
    frame = fitz.Rect(35, 42, 390, 155)
    strokes = fitz.Rect(25, 2, 401, 278)
    items = [dict(scissor=r, type="clip", items=[("re", r, 1)]) for r in (frame, frame, frame+(9, 4, -5, -3))]
    items.append(dict(scissor=strokes, type="clip", items=[("l",)] * 3))
    page = SimpleNamespace(rect=fitz.Rect(0, 0, 510, 620), get_drawings=lambda *, extended: items)
    assert _frames(page) == [frame]


def test_pixel_check_rejects_a_shift_or_an_asset_from_another_page(tmp_path):
    row = dict(asset_name="page_1_fig_1.png", crop_bbox=[20, 20, 157, 74])
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((60, 49), "1.25", fontsize=10)
        page.get_pixmap(clip=row["crop_bbox"], dpi=320).save(tmp_path / row["asset_name"])
        assert _photo(page, tmp_path, row)[1]["pixels_match"]
        shifted = dict(row, crop_bbox=[29, 20, 166, 74])
        assert not _photo(page, tmp_path, shifted)[1]["pixels_match"]
        with pytest.raises(ValueError, match="Wrong page"):
            _photo(page, tmp_path, dict(row, asset_name="page_2_fig_1.png"))


def test_appendix_labels_are_distinct_and_single_glyph_tex_retains_prefix_length():
    text = "A complete caption about observations."
    assert _label("Fig. A.1. " + text) != _label("Fig. 1. " + text)
    assert _label("Figure 3. Σ0 and other values") == _label(r"**Figure 3.** $\Sigma_{0}$ and other values")
    assert _label("Figure 3. σ0 and other values") != _label(r"**Figure 3.** $\sigmabar_{0}$ and other values")
    with pytest.raises(ValueError, match="Ambiguous"):
        _roster("1806.07366", ["Figure 1. " + text] * 2)
    with pytest.raises(ValueError, match="original labels"):
        _roster("1806.07366", ["Figure 1. " + text])
