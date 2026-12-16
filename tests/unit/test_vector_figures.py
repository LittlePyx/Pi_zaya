"""Validate vector-only layouts using both graphics and independent text cues."""
from __future__ import annotations

import pytest

fitz = pytest.importorskip("fitz")

from kb.converter.clipped_figures import Panel
from kb.converter.page_figure_metadata import extract_page_figure_caption_candidates
from kb.converter.plot_panels import verified_plot_panels
from kb.converter.vector_figures import _marginals, _outlined, _rectangles, _strip, separate_tables


def test_a_real_or_even_partly_unknown_table_prevents_the_plot_replacement():
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((55, 75), "Detector response")
        page.insert_text((55, 95), "Independent axis")
        clip = fitz.Rect(50, 48, 320, 189)
        panels = [Panel(clip, clip, caption={"fig_no": 2})]
        fake = "| Detector re | sponse |\n| --- | --- |\n| Independent | axis |"
        other = (fitz.Rect(52, 230, 188, 274), "| Name | Value |")
        assert separate_tables(page, None, [other, (clip, fake)], panels) == ([other], panels)
        for suffix in ["\n| 1 | 2 |", "\n| Related | conditions |", "\nunknown"]:
            tables = [(clip, fake + suffix)]
            assert separate_tables(page, None, tables, panels) == (tables, [])
        page.insert_text((55, 45), "Table 5. Independent comparison")
        assert separate_tables(page, None, [(clip, fake)], panels) == ([(clip, fake)], [])


def test_require_axis_aligned_clips_and_repeated_marginal_axes():
    shape = fitz.Quad((121, 60), (121, 108), (257, 60), (257, 108))
    bad = fitz.Quad((123, 60), (121, 108), (257, 60), (257, 108))
    frames = [fitz.Rect(121, 60, 257, 108), fitz.Rect(121, 108, 257, 242), fitz.Rect(257, 108, 292, 242)]
    cap = fitz.Rect(96, 270, 303, 310)
    clips = [dict(type="clip", items=[("qu", shape)], scissor=frames[0])]
    clips.extend(dict(type="clip", items=[("re", r, 1)], scissor=r) for r in frames[1:])
    assert not _marginals(_rectangles(clips), cap)
    assert not _marginals(_rectangles(clips + [dict(clips[0], items=[("qu", bad)]), *clips[1:]]), cap)
    boxes = _rectangles(clips * 2)
    assert _marginals(boxes, cap) == frames[0] | frames[-1]
    with fitz.open() as doc:
        page = doc.new_page()
        figure = {"bbox": tuple(cap), "fig_no": 8}
        assert not _outlined(page, [], boxes, figure)
        for box in frames:
            page.draw_rect(box)
        panel, = _outlined(page, [], boxes, figure)
        assert all(panel.clip.contains(r) for r in frames)
        assert not _outlined(page, [(frames[1], "Another section")], boxes, figure)
        page.draw_line((70, 150), (199, 150))
        assert not _outlined(page, [], boxes, figure)


def test_one_combined_crop_requires_two_titles_and_independent_plot_areas():
    a, b = fitz.Rect(50, 86, 155, 201), fitz.Rect(165, 86, 270, 201)
    boxes = [(r, 1) for r in (a, b)] + [(r + (8, 8, -8, -8), 5) for r in (a, b)]
    labels = [(fitz.Rect(81, 76, 124, 85), "Main"), (fitz.Rect(198, 76, 239, 85), "Other")]
    cap = dict(bbox=(50, 218, 274, 245), caption="Figure 4. Left panel and right panel show the results.")
    with fitz.open() as doc:
        page = doc.new_page()
        for r in (a, b):
            page.draw_rect(r)
        plot = _strip(page, labels, boxes, cap)
        assert plot and all(plot.clip.contains(r) for r, _ in labels)
        assert not _strip(page, labels[:-1], boxes, cap)
        assert not _strip(page, labels, boxes[:-1], cap)
        assert not _strip(page, labels, boxes, dict(cap, caption="Figure 4. A single curve."))


@pytest.mark.parametrize("defect", ["", "arrows", "nodes", "crossing", "prose"])
def test_recover_diagram_only_when_connectors_labels_and_clear_perimeter_agree(defect):
    with fitz.open() as doc:
        page = doc.new_page(width=392, height=620)
        for x in (60, 151, 242, 330):
            if defect != "nodes":
                page.draw_circle((x, 94), 9, color=(0, 0, 0), fill=(1, 1, 1))
            page.draw_line((x, 103), (x, 147))
            if defect != "arrows":
                page.draw_polyline([(x-2, 144), (x, 148), (x+2, 144), (x-2, 144)], fill=(0, 0, 0))
            page.insert_text((x + 16, 96), "A", fontsize=8)
            page.insert_text((x - 8, 167), "Output", fontsize=8)
        if defect == "crossing":
            page.draw_line((150, 20), (150, 112))
        if defect == "prose":
            page.insert_text((70, 70), "A separate discussion must remain readable outside this diagram.", fontsize=7)
        page.insert_text((57, 191), "Figure 3: A comparison of the four architectures at the upper site.", fontsize=10)
        caps = extract_page_figure_caption_candidates(page)
        result = verified_plot_panels(page, [], caps)
        assert bool(result) == (not defect)
        if result:
            assert result[0].clip.contains(fitz.Point(55, 94))
            assert result[0].clip.y1 < caps[0]["bbox"][1]
