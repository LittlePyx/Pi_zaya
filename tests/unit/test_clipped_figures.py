"""A panel, a tiny label, and a combined drawing are different physical units."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

fitz = pytest.importorskip("fitz")

from kb.converter.clipped_figures import _columns, _compound, _subcaptions
from kb.converter.shared_figure_captions import distinct_panel_links, order_printed_panels


def _data(labels):
    return {"blocks": [{"lines": [{"bbox": tuple(box), "spans": [{"text": s}]} for box, s in labels]}]}


def test_a_drawing_needs_its_own_graphics_and_all_the_small_rasters_inside_it():
    frame = fitz.Rect(20, 30, 240, 180)
    labels = [fitz.Rect(27 + i * 21, 45 + i * 12, 39 + i * 21, 51 + i * 12) for i in range(8)]
    images = [{"bbox": list(r)} for r in labels]
    page = SimpleNamespace(rect=fitz.Rect(0, 0, 512, 620), get_image_info=lambda: images)
    cap = fitz.Rect(21, 187, 241, 222)
    drawing = [{"type": "s", "rect": fitz.Rect(31, 95, 228, 95)}]

    def check(text=(), paths=drawing):
        return _compound(page, _data(text), paths, [frame], labels, cap)

    panel, = check()
    assert panel.asset_number == 8 and panel.clip.contains(frame) and not panel.clip.intersects(cap)
    assert not check([(fitz.Rect(29, 128, 224, 136), "This is a full line of the main text from another column.")])
    assert not check(paths=[])
    images.pop()
    assert not check()


def test_nested_clips_must_agree_with_both_columns_and_the_printed_comparison():
    canvas = fitz.Rect(40, 60, 520, 340)
    cap = fitz.Rect(40, 349, 520, 406)
    children = [fitz.Rect(x, y, x + 204, y + 125) for x in (45, 310) for y in (67, 211)]
    regions = [fitz.Rect(80, -120, 179, 830), fitz.Rect(330, 230, 478, 313)]
    caption = "The left panel compares depths. The right panel shows the residuals."
    with fitz.open() as doc:
        page = doc.new_page(width=610, height=790)

        def check(text=caption, clips=children):
            return _columns(page, _data([]), canvas, clips, regions, cap, text)

        a, b = check(clips=children + [children[0], fitz.Rect(66, 77, 149, 152)])
        assert (a.label, b.label) == ("left", "right")
        assert all(a.clip.contains(r) for r in children[:2])
        assert all(b.clip.contains(r) for r in children[2:])
        assert not a.clip.intersects(b.clip) and not b.clip.intersects(cap)
        assert not check("The left panel compares the two approaches.")
        assert not check(clips=children[:-1])
        page.draw_line((204, 176), (411, 176))
        assert not check()


def test_grid_requires_ordered_physical_labels_and_unambiguous_ownership():
    frames = [fitz.Rect(x, y, x + 130, y + 96) for x, y in [(35, 64), (210, 64), (35, 187), (210, 187)]]
    labels = [(fitz.Rect(r.x0 + 5, r.y1 + 4, r.x1 - 5, r.y1 + 14), f"({letter}) sea level")
              for r, letter in zip(frames, "abcd")]
    cap = fitz.Rect(30, 307, 340, 326)
    page = SimpleNamespace(rect=fitz.Rect(0, 0, 412, 560), get_image_info=lambda: [])
    regions = [frames[1], frames[0], fitz.Rect(35, 187, 265, 283)]

    def check(markers=labels, rows=regions):
        return _subcaptions(page, _data(markers), frames, rows, cap)

    panels = check()
    assert [p.label for p in panels] == ["b", "a", "c", "d"]
    assert not check(labels[:-1])
    assert not check([*labels[:-1], (labels[-1][0], "(a) sea level")])
    assert not check(rows=regions[:2] + [frames[2] | frames[3]])
    rows = {f"page_1_fig_{i}.png": dict(asset_name=f"page_1_fig_{i}.png", panel_label=p.label, page=1,
                                        bbox=list(p.frame), crop_bbox=list(p.clip)) for i, p in enumerate(panels, 1)}
    caption = "Figure 6. Comparison of sea levels across the four observation stations."
    rows["page_1_fig_3.png"].update(fig_no=6, caption=caption, caption_bbox=list(cap))
    links = [f"![Figure](./assets/{k})" for k in rows]
    md = "\n\n".join([*links, caption])
    assert distinct_panel_links(rows, md, 1)
    assert order_printed_panels(rows, md, 1).splitlines()[0] == links[1]
    mixed = md.replace(links[1], "The authors write about a separate result.\n\n" + links[1])
    assert order_printed_panels(rows, mixed, 1) == mixed
    rows["page_1_fig_4.png"]["panel_label"] = "c"
    assert not distinct_panel_links(rows, md, 1)
