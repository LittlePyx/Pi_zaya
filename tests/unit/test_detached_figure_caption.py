from __future__ import annotations

import json

import pytest

from kb.converter.structured_indices import rebuild_structured_indices_for_markdown


_IMAGE = "![Figure 8](./assets/page_4_fig_1.png)"
_LABEL = "**Figure 8.** Change in V at −2 °C and 0.90 V."
_PAGE = "<!-- kb_page: 4 -->"
_TEXT = "\n\n".join((_PAGE, _IMAGE, "Time (s)", "Signal strength", _LABEL))


def _rebuild(root, md, *, new=True, **changes):
    assets = root / "assets"
    if new:
        assets.mkdir()
        row = dict(page=4, index=1, asset_name="page_4_fig_1.png", fig_no=8, fig_ident="8",
                   caption="Figure 8 | Change in V at −2 °C and 0.90 V.", binding_source="caption_match")
        (assets / "figure_index.json").write_text(json.dumps({"figures": [{**row, **changes}]}), encoding="utf-8")
    return rebuild_structured_indices_for_markdown(root / "output.md", md_text=md)


def test_detached_caption_requires_its_complete_unique_page_text_and_preserves_image_identity(tmp_path):
    first = _rebuild(tmp_path, _TEXT)
    row, = first["figure_index"]["figures"]
    image, caption = row["block_ids"]
    assert image != caption
    blocks = {a["block_id"]: a for a in first["anchor_index"]["anchors"]}
    assert blocks[image]["kind"] == "figure" and blocks[image]["line_start"] == 3
    assert blocks[caption]["line_start"] == 9
    assert row["caption_anchor_id"] == blocks[caption]["anchor_id"]
    assert _rebuild(tmp_path, _TEXT, new=False)["figure_index"] == first["figure_index"]
    # Its old line can now point to unrelated text. Do not reuse the old anchor.
    updated = _rebuild(tmp_path, _TEXT.replace("−2", "+2"), new=False)["figure_index"]["figures"][0]
    assert not updated.get("caption_block_id") and not updated.get("caption_anchor_id")
    assert updated["block_ids"] == [image]


@pytest.mark.parametrize("doc", [
    _TEXT.replace("−2", "+2"),
    _TEXT.replace("0.90", "0.9"),
    _TEXT.replace("V at", "v at"),
    _TEXT.replace("**Figure 8.", "**Figure 9."),
    _TEXT.replace(_LABEL, _LABEL + " An additional condition applies."),
    _TEXT.replace(_LABEL, "In " + _LABEL),
    _TEXT.replace(_LABEL, "<!-- kb_page: 5 -->\n\n" + _LABEL),
    _TEXT.replace(_PAGE, ""),
    _TEXT + "\n\n" + _LABEL,
    _TEXT.replace(_LABEL, "~~~\n" + _LABEL + "\n~~~"),
])
def test_reject_unverified_detached_label(tmp_path, doc):
    row, = _rebuild(tmp_path, doc)["figure_index"]["figures"]
    assert not row.get("caption_block_id")


@pytest.mark.parametrize("row", [
    {"fig_ident": "8a"}, {"binding_source": "visual_order"}, {"figure_scope": "supplementary"},
    {"page": 5}, {"caption": "Figure 8 shows changes."},
])
def test_a_different_scope_or_missing_source_cannot_supply_a_caption(tmp_path, row):
    result = _rebuild(tmp_path, _TEXT, **row)
    assert not result["figure_index"]["figures"][0].get("caption_block_id")


def test_a_neighbouring_page_with_the_same_number_does_not_supply_the_anchor(tmp_path):
    doc = _TEXT.replace(_LABEL, "<!-- kb_page: 5 -->\n\n![Figure 8](./assets/other.png)\n\n" + _LABEL)
    row, = _rebuild(tmp_path, doc)["figure_index"]["figures"]
    assert not row.get("caption_block_id")


@pytest.mark.parametrize("metadata", [False, True])
def test_repeated_figure_numbers_on_other_pages_cannot_supply_captions_or_panel_descriptions(tmp_path, metadata):
    md = _TEXT.replace(_LABEL, "<!-- kb_page: 5 -->\n\n![Figure 8](./assets/page_5_fig_1.png)\n\n" + _LABEL)
    md += "\n\nA First region shows cells; B Second region shows tissue."
    if metadata:
        out = _rebuild(tmp_path, md, page=None)
    else:
        out = rebuild_structured_indices_for_markdown(tmp_path / "output.md", md_text=md)
    row = out["figure_index"]["figures"][0]
    assert not row.get("caption_block_id") and not row.get("caption_continuation")
    if not metadata:
        other = out["figure_index"]["figures"][1]
        assert other["caption_block_id"]
        assert "Second region" in other["caption_continuation"]


@pytest.mark.parametrize("split,joined,link", [
    ("corre- sponding", "corresponding", True),
    ("shar- ing", "sharing", True),
    ("low- and", "lowand", False),
    ("0.9- 10", "0.910", False),
    ("accuracy − 12", "accuracy 12", False),
    ("lower- bound", "lower-bound", False),
])
def test_only_confirm_an_internal_word_break_in_a_physical_caption(tmp_path, split, joined, link):
    label = "Figure 8. Results " + split + " to our observations."
    doc = _TEXT.replace(_LABEL, "**Figure 8.** Results " + joined + " to our observations.")
    row, = _rebuild(tmp_path, doc, caption=label, caption_bbox=[22, 131, 515, 160])["figure_index"]["figures"]
    assert bool(row.get("caption_block_id")) == link
