"""Do not guess plot boundaries from object counts or filename order."""
from __future__ import annotations

import pytest

fitz = pytest.importorskip("fitz")

from kb.converter.clipped_figures import Panel
from kb.converter.plot_canvases import _behind_top_edge, _whole_rasters
from kb.converter.plot_columns import combine_colour_scale, grid_columns
from kb.converter.vector_figures import _side_caption_plot, separate_tables


def _paths(box):
    return [dict(type="clip", scissor=box, items=[("re", box, 1)])] * 2


def _data(labels):
    return {"blocks": [{"lines": [{"bbox": tuple(b), "spans": [{"text": value}]} for b, value in labels]}]}


def _bitmap(page, rect, *, width=6, height=120):
    image = fitz.Pixmap(fitz.csRGB, width, height, bytes([40, 200, 55]) * width * height, 0)
    page.insert_image(rect, pixmap=image, keep_proportion=False)


@pytest.mark.parametrize("defect", ["", "seam", "label", "order", "owner", "overhang", "legend"])
def test_legend_and_three_columns_have_disjoint_ink_and_stable_filenames(defect, tmp_path, monkeypatch):
    with fitz.open() as doc:
        p = doc.new_page(width=390, height=488)
        area = fitz.Rect(30, 30, 360, 185)
        axes = [fitz.Rect(x, 56, x+76, 150) for x in (57, 167, 277)]
        labels, paths = [], []
        for a in axes:
            paths.extend(_paths(a))
            p.draw_rect(a)
            labels.extend([(fitz.Rect(a.x0+x, 155, a.x0+x+6, 165), str(x)) for x in (0, 36, 69)])
            if defect != "label":
                labels.append((fitz.Rect(a.x0-24, 72, a.x0-16, 132), "rate"))
        for x, colour in [(48, (1, 0, 0)), (192, (0, 0, 1))]:
            patch = fitz.Rect(x, 35, x+16, 41)
            labels.append((fitz.Rect(x+18, 34, x+80, 43), "blue set"))
            p.draw_rect(patch, fill=colour)
            if defect != "legend":
                paths.append(dict(type="f", fill=colour, rect=patch))
        if defect == "seam":
            p.draw_line((113, 74), (167, 74))
        if defect == "overhang":
            labels.append((fitz.Rect(241, 45, 257, 72), "tick"))
        if defect == "order":
            axes[1].y0 += 5
        inside = [r + (6, 6, -6, -6) for r in reversed(axes)]
        if defect == "owner":
            inside[2] = inside[1]
        panels = grid_columns(p, _data(labels), paths, area, inside, dict(fig_no=2))
        if defect:
            assert not panels
        else:
            assert [r.label for r in panels] == ["column"] * 3 + ["legend"]
            assert all(panel.clip.contains(box) for panel, box in zip(panels, inside))
            assert all(sum(panel.clip.contains(rect) for panel in panels) == 1 for rect, _ in labels)
            assert not any(a.clip.intersects(b.clip) for a in panels for b in panels if a is not b)
            from types import SimpleNamespace
            from kb.converter.plot_columns import verified_legend

            path = tmp_path / "legend.png"
            page = SimpleNamespace(get_text=lambda *_a, **_k: _data(labels),
                                   get_drawings=lambda **_k: paths, get_pixmap=p.get_pixmap)
            monkeypatch.setattr("kb.converter.plot_canvases._canvases", lambda *_: [area])
            rows = [dict(page=1, panel_label=a.label, fig_no=2, crop_bbox=list(a.clip)) for a in panels]
            p.get_pixmap(clip=panels[-1].clip, dpi=320).save(path)
            assert verified_legend([page], rows, rows[-1], path)
            assert not verified_legend([page], rows[1:], rows[-1], path)
            assert not verified_legend(None, rows, rows[-1], path)
            p.get_pixmap(clip=panels[0].clip, dpi=320).save(path)
            assert not verified_legend([page], rows, rows[-1], path)


@pytest.mark.parametrize("defect", ["", "no-image", "two-ticks", "offset", "unrelated", "no-axis"])
def test_narrow_bitmap_is_only_combined_when_the_scale_belongs_to_these_axes(defect):
    with fitz.open() as doc:
        p = doc.new_page()
        box = fitz.Rect(25, 30, 220, 180)
        other = fitz.Rect(234, 30, 420, 180)
        marks = fitz.Rect(65, 70, 141, 119)
        scale = fitz.Rect(177, 50, 182, 169)
        axes = fitz.Rect(50, 50, 170, 169)
        if defect != "no-image":
            _bitmap(p, scale, width=50 if defect == "unrelated" else 5)
        if defect == "offset":
            axes.y0 += 8
        paths = _paths(axes) if defect != "no-axis" else []
        ticks = [(fitz.Rect(187, y, 202, y+8), str(y)) for y in (55, 83, 111, 139)]
        if defect == "two-ticks":
            ticks = ticks[:2]
        kept = combine_colour_scale(p, _data(ticks), paths, [box, other], [marks, other, scale])
        assert kept == ({} if defect else {1: other, 2: marks | scale})


def test_raster_uses_its_printed_box_and_own_caption_next_to_a_vector_figure():
    with fitz.open() as doc:
        p = doc.new_page()
        left = fitz.Rect(32, 40, 270, 196)
        right = fitz.Rect(286, 40, 542, 218)
        captions = [dict(bbox=(286, 229, 542, 286))]
        assert _whole_rasters(p, [left], [left, right], captions) == [left]
        _bitmap(p, right, width=215, height=171)
        assert _whole_rasters(p, [left], [left, right], captions) == [left, right]
        assert _whole_rasters(p, [left], [left, right], []) == [left]
        assert _whole_rasters(p, [left], [left, right + (0, 0, 0, -4)], captions) == [left]


def test_a_running_header_above_the_plot_requires_a_white_strip_after_painting():
    with fitz.open() as doc:
        p = doc.new_page()
        frame = fitz.Rect(36, 51, 520, 309)
        title = fitz.Rect(117, 43, 370, 53)
        p.draw_line((161, 40), (161, 80))
        assert not _behind_top_edge(p, frame, title)
        p.draw_rect(frame, color=None, fill=(1, 1, 1))
        assert _behind_top_edge(p, frame, title)
        assert not _behind_top_edge(p, frame, title + (0, 0, 0, 6))
        p.draw_line((401, 49), (401, 80))
        assert not _behind_top_edge(p, frame, title)


def test_split_legend_requires_complete_words_from_matching_text_lines_inside_the_table():
    with fitz.open() as doc:
        page = doc.new_page()
        frame = fitz.Rect(33, 41, 310, 215)
        panels = [Panel(frame, frame, caption={"fig_no": 4})]
        labels = [(fitz.Rect(40, y, 199, y+10), f"Run {i} (group sample)") for i, y in enumerate((70, 88))]
        table = (fitz.Rect(36, 58, 254, 137), "| Run 0 (group sam | ple) |\n| --- | --- |\n| Run 1 (group sam | ple) |")
        assert separate_tables(page, _data(labels), [table], panels) == ([], panels)
        for broken in [table[1].replace("sam | ple)", " | sample)"), table[1].replace("0", "9")]:
            rows = [(table[0], broken)]
            assert separate_tables(page, _data(labels), rows, panels) == (rows, [])
        rows = [(table[0] + (0, 23, 0, 0), table[1])]
        assert separate_tables(page, _data(labels), rows, panels) == (rows, [])


def test_side_caption_requires_a_verified_clip_and_both_axis_titles():
    with fitz.open() as doc:
        p = doc.new_page(width=480, height=620)
        frame = fitz.Rect(90, 70, 330, 230)
        p.draw_rect(frame)
        cap = dict(bbox=(344, 70, 462, 209), caption="Figure 6. A measured trend. " * 4)
        labels = [(fitz.Rect(69, y, 86, y+10), "0.5") for y in (88, 124, 160)]
        labels += [(fitz.Rect(x, 235, x+17, 245), "4.4") for x in (120, 186, 260)]
        labels += [(fitz.Rect(173, 249, 256, 259), "Seconds"), (fitz.Rect(47, 90, 57, 200), "Count")]
        paths = _paths(frame)
        panel, = _side_caption_plot(p, paths, frame, labels, cap)
        assert all(panel.clip.contains(rect) for rect, _ in labels) and not panel.clip.intersects(fitz.Rect(cap["bbox"]))
        assert not _side_caption_plot(p, paths, frame, labels[:-1], cap)
        assert not _side_caption_plot(p, [], frame, labels, cap)
        p.draw_line((30, 136), (90, 136))
        assert not _side_caption_plot(p, paths, frame, labels, cap)

def test_side_caption_binding_is_only_allowed_for_the_exact_verified_clip():
    from types import SimpleNamespace

    from kb.converter.plot_panels import match_panel_captions

    def matcher(**kwargs):
        return kwargs["figure_entries"]

    converter = SimpleNamespace(_match_figure_entries_with_captions=matcher)
    frame = fitz.Rect(30, 32, 150, 177)
    cap = dict(bbox=[176, 45, 254, 151], fig_no=7, caption="Figure 7. A comparison.")
    panel = Panel(frame, frame + (-3, -3, 3, 3), caption=cap)
    for box, candidates in [(frame, [cap]), (panel.clip, []), (panel.clip, [cap, cap])]:
        result, = match_panel_captions(converter, None, [dict(crop_bbox=list(box))], [panel], candidates)
        assert "fig_no" not in result
    exact = dict(crop_bbox=list(panel.clip))
    row, = match_panel_captions(converter, None, [exact], [panel], [cap])
    assert row["fig_no"] == 7 and row["caption_bbox"] == cap["bbox"] and row["caption"] == cap["caption"]


@pytest.mark.parametrize("defect", ["", "missing-name", "touching", "line", "lost-sample"])
def test_lower_legend_needs_complete_samples_and_a_blank_seam(defect):
    from kb.converter.plot_columns import _lower_legend

    with fitz.open() as doc:
        p = doc.new_page(width=390, height=488)
        area = fitz.Rect(30, 30, 360, 219)
        labels = [(fitz.Rect(42, 172, 72, 190), "5.0")]
        lines = []
        for x in (50, 180):
            lines.append(dict(type="s", color=(.2, .6, .4), rect=fitz.Rect(x, 206, x + 12, 206)))
            labels.append((fitz.Rect(x+14, 201, x+62, 212), "Series"))
        if defect == "missing-name":
            labels.pop()
        if defect == "touching":
            labels[0][0].y1 = 200
        if defect == "line":
            p.draw_line((45, 171), (45, 209))
        if defect == "lost-sample":
            lines.pop()
        legend = _lower_legend(p, area, 165, labels, lines)
        if defect:
            assert legend is None
        else:
            assert legend.contains(labels[1][0]) and legend.contains(labels[2][0])
            assert legend.y0 > labels[0][0].y1


@pytest.mark.parametrize("defect", ["", "missing", "repeated", "owner", "crossing", "unlabelled"])
def test_two_rows_follow_the_printed_panel_letters_and_original_asset_order(defect):
    from kb.converter.labelled_plot_rows import labelled_rows

    with fitz.open() as doc:
        p = doc.new_page(width=390, height=488)
        area = fitz.Rect(30, 30, 360, 295)
        paths, labels, detected = [], [], []
        cap = dict(fig_no=2, caption="Results by (a), (b), (c), and (d).")
        for i, name in enumerate("acbd"):
            x, y = (60, 218)[i % 2], (55, 184)[i // 2]
            box = fitz.Rect(x, y, x+120, y+75)
            paths.extend(_paths(box))
            p.draw_rect(box)
            labels.extend([(fitz.Rect(x, y-18, x+61, y-7), f"({name}) sample"),
                           (fitz.Rect(x-14, y+10, x-9, y+53), "Error"),
                           (fitz.Rect(x+17, y+77, x+34, y+87), "0.5")])
            detected.insert(0, box + (4, 4, -4, -4))
        if defect == "missing":
            cap["caption"] = "(a) (b) (c)"
        if defect == "repeated":
            labels[0] = (labels[0][0], "(c) again")
        if defect == "owner":
            detected[1] = detected[0]
        if defect == "crossing":
            p.draw_line((102, 129), (102, 177))
        if defect == "unlabelled":
            labels.pop(4)
        panels = labelled_rows(p, _data(labels), paths, area, detected, cap)
        if defect:
            assert panels == []
        else:
            assert [a.label for a in panels] == list("dbca")
            assert all(a.clip.contains(b) for a, b in zip(panels, detected))
            assert all(sum(a.clip.contains(b) for a in panels) == 1 for b, _ in labels)


@pytest.mark.parametrize("defect", ["", "prose", "misaligned", "sparse", "label", "double"])
def test_outlined_appendix_plots_require_dense_aligned_frames_and_one_compound_caption(defect):
    from types import SimpleNamespace

    from kb.converter.plot_canvases import appendix_panel

    paths = []
    labels = [(fitz.Rect(31, 180, 362, 196), "Fig. A.8. Residuals from the combined observations.")]
    for x in [32, 141, 250]:
        b = fitz.Rect(x, 30, x+112, 170)
        paths.append(dict(level=0, type="clip", items=[("re", b, 1)], scissor=b))
        paths.extend([dict(level=1, type="s", rect=b + (6, 6, -6, -6))] * 110)
    if defect == "prose":
        labels.append((fitz.Rect(120, 110, 190, 120), "the adjacent text"))
    if defect == "misaligned":
        paths[0]["scissor"].y0 += 3
    if defect == "sparse":
        del paths[-16:]
    if defect == "label":
        labels[0] = labels[0][0], "Fig. A.8, which illustrates the residuals."
    if defect == "double":
        labels *= 2
    page = SimpleNamespace(rect=fitz.Rect(0, 0, 390, 488), get_drawings=lambda *, extended: paths)
    panels = appendix_panel(page, _data(labels), [])
    if defect:
        assert not panels
    else:
        panel, = panels
        assert panel.clip.contains(fitz.Rect(32, 30, 362, 170)) and not panel.caption
        assert not panel.clip.intersects(labels[0][0])
