from __future__ import annotations

import json

import pytest

from kb.converter.page_figure_metadata import reconcile_figure_metadata_from_markdown

_CAPTION = "Figure 8. Top and bottom panels show the calibrated result at −2 degrees."
_FIRST = "![Figure](./assets/page_4_fig_1.png)"
_LAST = "![Figure 8](./assets/page_4_fig_2.png)"
_PAGE = "<!-- kb_page: 4 -->"
_MD = "\n\n".join((_PAGE, _FIRST, "0.01", "Units", _LAST, _CAPTION))


def _entries():
    return [
        dict(page=4, index=1, asset_name="page_4_fig_1.png", bbox=[20, 40, 160, 125]),
        dict(page=4, index=2, asset_name="page_4_fig_2.png", bbox=[195, 40, 335, 125],
             fig_no=8, fig_ident="8", caption=_CAPTION, caption_bbox=[12, 150, 345, 176]),
    ]


def _publish(path, entries, document):
    for row in entries:
        (path / row["asset_name"]).write_bytes(b"png")
    (path / "page_4_fig_index.json").write_text(json.dumps({"page": 4, "figures": entries}), encoding="utf-8")
    return list(reconcile_figure_metadata_from_markdown(md=document, assets_dir=path).values())


def test_nearby_markdown_caption_search_stops_at_page_markers_in_both_directions(tmp_path):
    page = _entries()[:1]
    for doc in (_CAPTION + "\n" + _PAGE + "\n" + _FIRST, _FIRST + "\n<!-- kb_page: 5 -->\n" + _CAPTION):
        [row] = _publish(tmp_path, page, doc)
        assert not row["paper_figure_number"]
        assert not row.get("caption")


@pytest.mark.parametrize("stacked", [False, True])
def test_distinct_crops_keep_their_own_identity_with_one_shared_caption(tmp_path, stacked):
    entries = _entries()
    if stacked:
        entries[0]["bbox"] = [20, 20, 300, 75]
        entries[1]["bbox"] = [21, 92, 301, 139]
    first, last = _publish(tmp_path, entries, _MD)
    assert first["caption"] == last["caption"] == _CAPTION
    assert first["binding_source"] == "shared_caption"
    assert first["shared_caption_from"] == last["asset_name"]
    assert last["binding_source"] == "caption_match"
    assert first["figure_id"] == "fig_008_p004_i01"
    assert last["figure_id"] == "fig_008_p004_i02"
    assert not (tmp_path / "fig_8.png").exists()
    assert json.loads((tmp_path / "page_4_fig_1.meta.json").read_text(encoding="utf-8")) == first
    assert json.loads((tmp_path / "figure_index.json").read_text(encoding="utf-8"))["figures"] == [first, last]
    assert list(reconcile_figure_metadata_from_markdown(md=_MD, assets_dir=tmp_path).values()) == [first, last]
    after = reconcile_figure_metadata_from_markdown(md=_MD.split(_LAST)[0], assets_dir=tmp_path)
    assert not after[first["asset_name"]]["paper_figure_number"]


@pytest.mark.parametrize("change", [
    {"bbox": None}, {"bbox": [5, 7, 6, 8]}, {"bbox": [20, 0, 135, 60]},
    {"bbox": [190, 40, 320, 125]}, {"bbox": [370, 40, 520, 125]},
    {"bbox": [20, 90, float("inf"), 130]}, {"bbox": ["", 21, 50, 60]},
    {"caption_bbox": [20, 148, 160, 177]}, {"fig_no": 12, "fig_ident": "12"},
])
def test_competing_or_unconfirmed_geometry_keeps_the_original_number(tmp_path, change):
    entries = _entries()
    entries[0].update(change)
    first, _ = _publish(tmp_path, entries, _MD)
    assert first["paper_figure_number"] == change.get("fig_no")
    assert not first.get("shared_caption_from")


@pytest.mark.parametrize("doc", [
    _MD.replace(_PAGE, ""), _MD.replace(_PAGE, "<!-- kb_page: 3 -->"),
    _MD.replace(_LAST, "<!-- kb_page: 5 -->\n" + _LAST),
    _MD.replace(_LAST, "## Another section\n" + _LAST),
    _MD.replace("Units", "We next examine several independent results from another experiment."),
    _MD.replace("−2", "+2"), _MD + "\n\n" + _CAPTION.replace("−2", "+2"),
    _MD.replace("![Figure]", "![Figure 7]"), _MD.replace("Units", _FIRST),
    _MD + "\n\n**Figure 9.** An unrelated comparison.",
])
def test_do_not_propagate_an_ambiguous_caption_or_invent_an_association(tmp_path, doc):
    first, _ = _publish(tmp_path, _entries(), doc)
    assert not first.get("paper_figure_number")
    assert not first.get("shared_caption_from")


def _grid():
    boxes = [[31, 20, 155, 149], [210, 19, 334, 149], [31, 187, 155, 316], [219, 199, 335, 309]]
    caption = "Figure 9 | (a) First. (b) Control. (c) Comparison. (d) Final."
    values = [dict(page=4, index=i, asset_name=f"page_4_fig_{i}.png", bbox=b) for i, b in enumerate(boxes, 1)]
    values[2].update(caption=caption, caption_bbox=[10, 345, 378, 405], fig_ident="9", fig_no=9)
    images = [f"![Figure](./assets/{v['asset_name']})" for v in values]
    return values, "\n\n".join([_PAGE, *images, caption])


def test_caption_remap_preserves_every_distinct_panel_in_a_labelled_grid(tmp_path):
    from kb.converter.page_image_markdown import remap_page_image_links_by_caption

    entries, doc = _grid()
    index = {row["asset_name"]: row for row in entries}
    assert remap_page_image_links_by_caption(doc, page_index=3, figure_meta_by_asset=index) == doc
    assert [row["fig_no"] for row in _publish(tmp_path, entries, doc)] == [9] * 4


def test_an_irregular_grid_cannot_assign_the_rest_of_the_captions(tmp_path):
    entries, doc = _grid()
    entries[0]["bbox"] = [300, 31, 340, 140]
    assert not _publish(tmp_path, entries, doc)[0].get("fig_no")


def test_panel_remap_can_still_recover_an_absent_target():
    from kb.converter.page_image_markdown import remap_page_image_links_by_caption

    index = {row["asset_name"]: row for row in _entries()}
    doc = _FIRST + "\n" + _CAPTION
    assert "page_4_fig_2.png" in remap_page_image_links_by_caption(doc, page_index=3, figure_meta_by_asset=index)


def _match_second(overrides=None, duplicate=False):
    from types import SimpleNamespace
    from kb.converter.page_figure_metadata import match_figure_entries_with_captions

    entries = [{"bbox": [80, 42, 490, 250]}, {"bbox": [81, 360, 489, 691]}]
    first = dict(fig_no=4, fig_ident="4", caption="Figure 4. First plot for the baseline.", bbox=[40, 264, 530, 350])
    last = dict(fig_no=5, fig_ident="5", caption="Figure 5. A different comparison.", bbox=[40, 605, 530, 675])
    last.update(overrides or {})
    page = SimpleNamespace(rect=SimpleNamespace(height=750))
    captions = [first, last, last.copy()] if duplicate else [first, last]
    return match_figure_entries_with_captions(page=page, figure_entries=entries, caption_candidates=captions)


def test_two_stacked_figures_can_have_separate_labels_at_the_bottom_of_their_rectangles():
    first, last = _match_second()
    assert first["fig_no"] == 4 and last["fig_no"] == 5
    assert last["caption_bbox"] == [40, 605, 530, 675]
    assert not _match_second(duplicate=True)[1].get("fig_no")


@pytest.mark.parametrize("change", [
    {"caption": "Figure 5 shows results in the next section."},
    {"bbox": [114, 419, 443, 455]}, {"bbox": [265, 630, 302, 670]},
    {"bbox": [350, 630, 600, 665]}, {"fig_no": 4, "fig_ident": "4"},
])
def test_an_internal_label_must_not_turn_another_crop_into_a_figure(change):
    assert not _match_second(change)[1].get("fig_no")


def test_identical_saved_crops_are_not_separate_panels(tmp_path):
    from kb.converter.shared_figure_captions import distinct_panel_links

    entries = _entries()
    for entry in entries:
        entry["crop_bbox"] = [16, 20, 341, 190]
    assert not distinct_panel_links({r["asset_name"]: r for r in entries}, _MD, 4)
    first, _ = _publish(tmp_path, entries, _MD)
    assert not first.get("fig_no")


def test_separate_upper_figure_and_lower_left_right_pair_need_both_printed_captions(tmp_path):
    left, right = _entries()
    left.update(index=3, asset_name="page_4_fig_3.png", bbox=[20, 212, 160, 312])
    label = "Figure 8. Left: temperature at noon. Right: temperature at midnight."
    right.update(bbox=[175, 221, 345, 312], caption=label, caption_bbox=[18, 342, 345, 378])
    prior = "Figure 7. Summary of the site survey."
    upper = dict(page=4, index=1, asset_name="page_4_fig_1.png", bbox=[26, 18, 335, 98], fig_no=7,
                 fig_ident="7", caption=prior, caption_bbox=[18, 112, 344, 138])
    before = _FIRST.replace("[Figure]", "[Figure 7]")
    after = _FIRST.replace("_1.png", "_3.png")
    md = "\n\n".join((_PAGE, before, prior, after, _LAST, label))
    entries = [upper, right, left]
    rows = _publish(tmp_path, entries, md)
    assert [r.get("fig_no") for r in rows] == [7, 8, 8]
    assert rows[2]["shared_caption_from"] == right["asset_name"]
    assert list(reconcile_figure_metadata_from_markdown(md=md, assets_dir=tmp_path).values()) == rows
    for damaged in (md.replace(prior, ""), md.replace(before, ""), md.replace(after, after + "\n" + after),
                    md.replace(label, label.replace("noon", "dawn")), md.replace(_LAST, "## Later\n" + _LAST)):
        assert not _publish(tmp_path, entries, damaged)[2].get("shared_caption_from")


def test_formula_on_the_same_page_cannot_redirect_a_panel_or_join_two_separate_figures(tmp_path):
    from kb.converter.page_image_markdown import remap_page_image_links_by_caption
    from kb.converter.shared_figure_captions import has_plot_caption
    from kb.equation_images import PrintedEquation

    entries = _entries()
    for e in entries:
        e["panel_label"] = "column"
    meta = {e["asset_name"]: e for e in entries}
    eq = PrintedEquation(4, "8b", "page_4_eq_1.png").markdown()
    md = "\n\n".join((_PAGE, _LAST, _FIRST, _CAPTION, eq))
    assert has_plot_caption(meta, md, 4)
    assert not has_plot_caption(meta, md.replace("page_4_eq", "page_5_eq"), 4)
    assert remap_page_image_links_by_caption(md, page_index=3, figure_meta_by_asset=meta) == md
    assert len(_publish(tmp_path, entries, _MD + "\n\n" + eq)) == 2
    assert _publish(tmp_path, entries, _MD + "\n\n" + eq)[0]["shared_caption_from"] == entries[1]["asset_name"]
    separated = _MD.replace(_FIRST, _FIRST + "\n\n" + eq)
    assert not _publish(tmp_path, entries, separated)[0].get("shared_caption_from")
