"""Exercise physical plot evidence on fresh, synthetic PDF pages."""
from __future__ import annotations

import pytest

fitz = pytest.importorskip("fitz")

from kb.converter.page_figure_metadata import extract_page_figure_caption_candidates
from kb.converter.page_image_markdown import inject_page_image_captions_from_meta, normalize_page_image_caption_order
from kb.converter.plot_panels import verified_plot_panels

_CAPTION = "Figure 5. (a) Site one. (b) Site two. (c) Reference station."


def _sheet(doc, *, labels="abc", omit_axis=False, seam=False):
    page = doc.new_page(width=600, height=440)
    white = (1, 1, 1)
    page.draw_rect((30, 60, 570, 202), color=None, fill=white)
    for j, label in enumerate(labels):
        x = 54 + 180 * j
        page.draw_rect((x, 82, x + 132, 176), color=None, fill=white)
        if not (j == 0 and omit_axis):
            page.draw_line((x, 82), (x, 176))
        page.draw_line((x, 176), (x + 132, 176))
        page.insert_text((x + 10, 74), f"{label}) Water level", fontsize=8)
        page.insert_text((x - 22, 96), "17", fontsize=8)
        page.insert_text((x + 34, 193), "Day of year", fontsize=8)
    if seam:
        page.draw_line((172, 135), (240, 135))
    page.insert_text((30, 229), _CAPTION + " " + "Site details. " * 8, fontsize=8)
    return page


def _rects():
    return [fitz.Rect(450, 110, 525, 160), fitz.Rect(261, 108, 336, 153)]


def test_recovers_a_left_plot_without_reassigning_an_existing_asset_or_omitting_its_tick_labels():
    with fitz.open() as doc:
        page = _sheet(doc)
        caps = extract_page_figure_caption_candidates(page)
        result = verified_plot_panels(page, _rects(), caps)
        assert [p.label for p in result] == ["c", "b", "a"]
        assert all(panel.clip.contains(r) for panel, r in zip(result, _rects()))
        for i, panel in enumerate(reversed(result)):
            assert panel.clip.contains(fitz.Point(33 + 180 * i, 96))
            assert panel.clip.contains(fitz.Point(112 + 180 * i, 193))
            assert panel.clip.y1 < caps[0]["bbox"][1]
            assert not any(panel.clip.intersects(p.clip) for p in result if p != panel)


@pytest.mark.parametrize("defect", ["axis", "line", "title", "caption", "order", "duplicate", "overlap", "rotation"])
def test_ambiguous_frame_or_nonempty_gutter_aborts_the_whole_suggestion(defect):
    with fitz.open() as doc:
        page = _sheet(doc, labels="abb" if defect == "title" else "abc", omit_axis=defect == "axis", seam=defect == "line")
        rows = _rects()
        caps = extract_page_figure_caption_candidates(page)
        if defect == "caption":
            caps += caps
        if defect == "order":
            caps[0]["caption"] = _CAPTION.replace("(b)", "(d)")
        if defect == "duplicate":
            rows[1] = rows[0]
        if defect == "overlap":
            rows[1] = fitz.Rect(216, 82, 426, 176)
        if defect == "rotation":
            page.set_rotation(90)
        assert not verified_plot_panels(page, rows, caps)


def test_a_caption_after_a_plot_row_must_not_also_appear_inside_the_row():
    with fitz.open() as doc:
        page = _sheet(doc)
        caps = extract_page_figure_caption_candidates(page)
        panels = verified_plot_panels(page, _rects(), caps)
        meta = {f"page_1_fig_{i}.png": dict(page=1, bbox=list(p.frame), crop_bbox=list(p.clip), panel_label=p.label,
                                            asset_name=f"page_1_fig_{i}.png") for i, p in enumerate(panels, 1)}
        meta["page_1_fig_2.png"].update(fig_no=5, caption=_CAPTION, caption_bbox=caps[0]["bbox"])
        images = "\n\n".join(f"![Figure](./assets/{name})" for name in reversed(meta))
        original = images + "\n\n*" + _CAPTION + "*"
        for operation in (inject_page_image_captions_from_meta, normalize_page_image_caption_order):
            assert operation(original, page_index=0, figure_meta_by_asset=meta) == original
            assert _CAPTION in operation(images, page_index=0, figure_meta_by_asset=meta)


def test_the_scanner_flags_old_crops_without_modifying_any_reading_anchors(tmp_path):
    import json

    from kb.converter.figure_assets import refresh_figure_assets_from_pdf, scan_figure_asset_quality
    from kb.converter.plot_panels import incomplete_layouts

    source = tmp_path / "article.pdf"
    assets = tmp_path / "assets"
    assets.mkdir()
    rows = [dict(asset_name=f"page_1_fig_{i}.png", page=1, index=i, bbox=list(r), crop_bbox=list(r),
                 fig_no=5 if i == 2 else None) for i, r in enumerate(_rects(), 1)]
    index = assets / "figure_index.json"
    index.write_text(json.dumps({"figures": rows}), encoding="utf-8")
    md = tmp_path / "article.md"
    md.write_text("\n\n".join(f"![Figure](./assets/{r['asset_name']})" for r in rows), encoding="utf-8")
    with fitz.open() as doc:
        page = _sheet(doc)
        panels = verified_plot_panels(page, _rects(), extract_page_figure_caption_candidates(page))
        assert incomplete_layouts(doc, rows) == {1: (2, 3)}
        assert not incomplete_layouts(None, rows)
        assert not incomplete_layouts(doc, [dict(r, page=11) for r in rows])
        assert not incomplete_layouts(doc, [dict(r, bbox=None) for r in rows])
        assert not incomplete_layouts(doc, [dict(r, fig_no=7) for r in rows])
        assert not incomplete_layouts(doc, [dict(page=1, fig_no=5, bbox=list(p.frame), crop_bbox=list(p.clip))
                                            for p in panels])
        doc.save(source)
    before = {p: p.read_bytes() for p in [source, md, index]}
    report = scan_figure_asset_quality(md, source_pdf_path=source)
    assert report["issue_counts"]["incomplete_figure_layout"] == 1
    assert report["refresh_recommended"]
    result = refresh_figure_assets_from_pdf(md, source)
    assert not result["ok"] and result["requires_reconversion"]
    assert before == {p: p.read_bytes() for p in before}
    assert list(assets.iterdir()) == [index]
