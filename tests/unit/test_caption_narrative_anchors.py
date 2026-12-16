from __future__ import annotations

import pytest

from kb.converter.page_figure_metadata import extract_page_figure_caption_candidates
from kb.converter.post_processing import postprocess_markdown
from kb.converter.shared_figure_captions import associate_panels, distinct_panel_links
from kb.converter.structured_indices import rebuild_structured_indices_for_markdown
from kb.source_blocks import build_source_blocks, extract_figure_identity

_IMG = "![Figure](./assets/page_4_fig_1.png)"
_LABEL = "**Figure 8.** Measurements for paired data."
_START = "<!-- kb_page: 4 -->\n\n"


def test_extract_only_caption_from_a_block_containing_a_narrative_and_a_label():
    pytest.importorskip("fitz")
    lines = [
        {"spans": [{"text": value}], "bbox": [12, y, 323, y+12]}
        for value, y in [("Figure 7 shows the other analysis.", 44), ("Figure 8: Sensor data.", 85)]
    ]
    d = {"blocks": [{"lines": lines, "bbox": [12, 44, 323, 97]}]}
    rows = extract_page_figure_caption_candidates(object(), page_dict=d)
    assert [(r["fig_no"], r["caption"]) for r in rows] == [(8, "Figure 8: Sensor data.")]
    assert rows[0]["bbox"][1] == 85
    d["blocks"][0]["lines"] = lines[:1]
    assert not extract_page_figure_caption_candidates(object(), page_dict=d)


@pytest.mark.parametrize("line", ["Figure 8 shows the main result.", "In Figure 8 we use another measure.",
                                  "Figures 8(a-d) show the observations.", "Results for Fig. 8 are elsewhere."])
def test_a_nearby_mention_cannot_steal_the_printed_caption_anchor(line):
    name = "page_4_fig_1.png"
    meta = {name: dict(fig_no=8, caption=_LABEL)}
    for text in ("\n\n".join([line, _IMG, _LABEL]), "\n\n".join([_LABEL, _IMG, line]), "\n\n".join([_IMG, line])):
        blocks = build_source_blocks(_START + text, doc_id="test", figure_meta_by_asset=meta)
        assert not next(b for b in blocks if b["raw_text"] == line).get("figure_role")
        if _LABEL in text:
            caption = next(b for b in blocks if b["raw_text"] == _LABEL)
            assert (caption["figure_key"], caption["figure_role"]) == ("main:8", "caption")


@pytest.mark.parametrize("label", ["Figure S8", "Fig.S8", "FigureS8", "Supplementary Fig. 8", "Figure s8"])
def test_explicit_supplementary_labels_remain_separate_from_plural_mentions(label):
    assert not extract_figure_identity("Figures 8 and 9")
    assert not extract_figure_identity("Figs 8 and 9")
    assert extract_figure_identity(label + ". Trend across studies.")["figure_key"] == "supplementary:8"


def test_shared_caption_wins_over_discussion_next_to_a_later_panel(tmp_path):
    import json

    figures = [dict(page=4, index=n, asset_name=f"page_4_fig_{n}.png", fig_no=8, caption=_LABEL,
                    figure_id=f"fig_008_p004_i{n:02d}") for n in (1, 2)]
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "figure_index.json").write_text(json.dumps({"figures": figures}), encoding="utf-8")
    md = _START + "\n\n".join([_IMG, _LABEL, "x = 1", _IMG.replace("_1.", "_2."), "In Figure 8 we see a change."])
    result = rebuild_structured_indices_for_markdown(tmp_path / "output.md", md_text=md)
    one, two = result["figure_index"]["figures"]
    assert one["caption_block_id"] == two["caption_block_id"]
    assert one["figure_block_id"] != two["figure_block_id"]
    anchors = result["anchor_index"]["anchors"]
    assert next(a for a in anchors if a["block_id"] == two["caption_block_id"])["line_start"] == 5


def test_a_marked_caption_below_an_axis_label_in_the_same_paragraph_is_preserved():
    md = _START + _IMG + "\n\nSignal (dB)\n" + _LABEL
    blocks = build_source_blocks(md, doc_id="test", figure_meta_by_asset={"page_4_fig_1.png": {"fig_no": 8}})
    assert blocks[-1]["figure_role"] == "caption"
    assert blocks[-1]["figure_key"] == "main:8"


def test_appendix_label_keeps_its_caption_and_never_inherits_a_number_from_the_rest_of_the_text():
    md = _START + _IMG + "\n\nFig. A.1. The equivalent of Fig. 5 with different weights."
    text = postprocess_markdown(md)
    assert "**Figure A.1.**" in text and postprocess_markdown(text) == text
    figure, caption = build_source_blocks(text, doc_id="test")
    assert not figure.get("paper_figure_number") and not caption.get("figure_key")
    assert caption["figure_role"] == "caption"
    assert caption["linked_figure_block_id"] == figure["block_id"]


@pytest.mark.parametrize("label", ["Figure 8b.", "Fig. 8a:", "图 8", "第 8 张图"])
def test_explicit_labels_still_link_to_the_previous_generic_image(label):
    md = _START + _IMG + "\n\n" + label + " Trial measurement."
    figure, caption = build_source_blocks(md, doc_id="test")
    assert figure["paper_figure_number"] == 8
    assert caption["linked_figure_block_id"] == figure["block_id"]


def _figures(rectangles):
    return [dict(page=4, index=i, asset_name=f"page_4_fig_{i}.png", bbox=rect, crop_bbox=rect)
            for i, rect in enumerate(rectangles, 1)]


def _document(rows, label):
    return _START + "\n\n".join([f"![Figure](./assets/{r['asset_name']})" for r in rows] + [label])


@pytest.mark.parametrize("conflict", ["", "short_crop", "wide_gap", "different_number", "overlap"])
def test_a_short_outer_panel_above_a_legend_needs_aligned_saved_crops(conflict):
    rows = _figures([[60 + i*100, 60, 140 + i*100, 195 if i < 3 else 129] for i in range(4)])
    for r in rows:
        a, _, b, _ = r["bbox"]
        r["crop_bbox"] = [a - 4, 56, b + 4, 201]
    rows[1].update(caption_bbox=[42, 225, 503, 290], fig_no=8, caption=_LABEL)
    if conflict == "short_crop":
        rows[-1]["crop_bbox"][-1] = 137
    if conflict == "wide_gap":
        rows[3].update(bbox=[418, 60, 498, 129], crop_bbox=[414, 56, 502, 201])
    if conflict == "overlap":
        rows[3].update(bbox=[337, 60, 417, 129], crop_bbox=[333, 56, 421, 201])
    if conflict == "different_number":
        rows[3].update(fig_no=9)
    doc = _document(rows, _LABEL) + "\n\nAs shown in\n**Figure 8.**, the rates agree."
    associate_panels(rows, doc, {rows[1]["asset_name"]: _LABEL})
    if conflict:
        assert not rows[0].get("fig_no")
    else:
        assert [r["fig_no"] for r in rows] == [8]*4
        assert rows[3]["shared_caption_from"] == rows[1]["asset_name"]


@pytest.mark.parametrize("conflict", ["", "left_only", "two_figures", "gap", "no_top", "bad_box", "wrong_order"])
def test_caption_remap_may_preserve_a_pair_below_an_independent_plot_only_if_its_layout_agrees(conflict):
    rows = _figures([[48, 50, 230, 185], [290, 295, 470, 480], [57, 304, 226, 481]])
    rows[0].update(caption_bbox=[41, 207, 245, 241], fig_no=8, caption=_LABEL)
    caption = "Figure 9. Left: baseline. Right: measurements using adjusted weights."
    rows[2].update(caption_bbox=[41, 522, 520, 605], fig_no=9, caption=caption)
    if conflict == "left_only":
        rows[2]["caption"] = "Figure 9. Left: baseline measurements for the experiment."
    if conflict == "two_figures":
        rows[1].update(fig_no=12)
    if conflict == "gap":
        rows[1]["bbox"] = [433, 294, 478, 480]
    if conflict == "no_top":
        rows[0].update(bbox=None, crop_bbox=None)
    if conflict == "bad_box":
        rows[0]["caption_bbox"] = ["x"]
    if conflict == "wrong_order":
        rows[0]["caption_bbox"] = [41, 207, 245, 309]
    index = {r["asset_name"]: r for r in rows}
    assert distinct_panel_links(index, _document(rows, caption), 4) is (not conflict)


def _retained(scale):
    if scale:
        boxes = [[80, 110, 440, 610], [460, 289, 468, 438]]
        crops = [[65, 95, 539, 672], [454, 275, 515, 460]]
        label = "**Figure 8.** Forecast at the three times."
        caption = [62, 631, 535, 660]
    else:
        boxes = [[80, 80, 260, 188], [390, 105, 508, 162]]
        crops = [[60, 60, 265, 220], [386, 97, 515, 220]]
        label = "**Figure 8.** Predictions. (a) Baseline. (b) Final skill."
        caption = [55, 234, 533, 265]
    rows = _figures(boxes)
    rows[0].update(caption_bbox=caption, fig_no=8, caption=label)
    for row, crop in zip(rows, crops):
        row["crop_bbox"] = crop
    return rows, label


@pytest.mark.parametrize("scale", [False, True])
def test_already_retained_details_can_use_the_confirmed_label_of_their_own_plot(scale):
    rows, label = _retained(scale)
    doc = _document(rows, label)
    # This is a post-cleanup association. Do not reinsert a colour bar
    # removed during the initial remap.
    assert not distinct_panel_links({r["asset_name"]: r for r in rows}, doc, 4)
    associate_panels(rows, doc, {rows[0]["asset_name"]: label})
    assert rows[1]["shared_caption_from"] == rows[0]["asset_name"]
    assert rows[1]["fig_no"] == rows[0]["fig_no"] == 8


@pytest.mark.parametrize("change", ["detached_scale", "wrong_center", "too_wide", "no_crops",
                                     "bad_axis", "not_labelled", "intervening", "mismatch"])
def test_do_not_propagate_from_similar_but_unconfirmed_details(change):
    rows, label = _retained(change in {"detached_scale", "wrong_center", "too_wide", "no_crops"})
    if change == "detached_scale":
        rows[0]["crop_bbox"][2] = 450
    if change == "wrong_center":
        rows[1].update(bbox=[460, 160, 468, 309], crop_bbox=[454, 128, 515, 329])
    if change == "too_wide":
        rows[1]["bbox"][2] = 505
    if change == "no_crops":
        for row in rows:
            row.pop("crop_bbox")
    if change == "bad_axis":
        rows[1]["crop_bbox"][-1] -= 25
    if change == "not_labelled":
        label = label.replace("(b)", "(d)")
        rows[0]["caption"] = label
    doc = _document(rows, label)
    if change == "intervening":
        doc = doc.replace(label, "## Another plot\n\n" + label)
    if change == "mismatch":
        doc = doc.replace("Baseline", "Control")
    associate_panels(rows, doc, {rows[0]["asset_name"]: label})
    assert not rows[1].get("fig_no")
