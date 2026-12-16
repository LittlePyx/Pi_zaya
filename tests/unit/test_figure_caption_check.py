from __future__ import annotations

import json

import pytest

from kb.converter.md_analyzer import MarkdownAnalyzer


def _document(folder, *, detached=False, long=False):
    paper = folder / "paper.md"
    assets = folder / "assets"
    assets.mkdir()
    name = "page_1_fig_2.png"
    caption = "Figure 6. Observations " + ("at site one " * (114 if long else 1)) + "were −0.4 degrees."
    lines = ["<!-- kb_page: 1 -->", f"![Figure](./assets/{name})", *([""] * 12), caption]
    actual = "\n".join(lines)
    paper.write_text(actual, encoding="utf-8")
    records = [
        dict(block_id="a", kind="figure", asset_name=name, line_start=2, line_end=2, page_start=1, page_end=1,
             paper_figure_number=6, figure_key="main:6"),
        dict(block_id="b", kind="paragraph", text=caption[:1200], page_start=1, page_end=1,
             line_start=len(lines), line_end=len(lines)),
    ]
    if not detached:
        records[1].update(paper_figure_number=6, figure_key="main:6", figure_role="caption")
    items = [dict(asset_name=name, caption=caption, fig_no=6, paper_figure_number=6, page=1,
                  figure_block_id="a", caption_block_id="b", shared_caption_from="page_1_fig_1.png")]
    for file, field, rows in [("anchor_index", "anchors", records), ("figure_index", "figures", items)]:
        payload = {"doc_id": "trace", "doc_path": str(paper), field: rows}
        (assets / (file + ".json")).write_text(json.dumps(payload), encoding="utf-8")
    return paper, actual


@pytest.mark.parametrize("detached, long", [(True, False), (False, False), (False, True)])
def test_a_full_numbered_caption_matches_only_with_current_line_identity(tmp_path, detached, long):
    path, md = _document(tmp_path, detached=detached, long=long)

    def warnings(text):
        return [q for q in MarkdownAnalyzer().analyze(text, path)
                if q.category == "caption" and q.severity == "warning"]

    assert not warnings(md)
    assert warnings(md.replace("−0.4", "0.4"))
    assert warnings(md.replace("Figure 6.", "Figure 9."))
    assert warnings(md.replace("page_1_fig_2", "page_1_fig_3"))
    assert warnings(md.replace("\n\n", "\n<!-- kb_page: 2 -->\n", 1))
    assert warnings("\n" + md)
    (tmp_path / "assets" / "anchor_index.json").write_text("{", encoding="utf-8")
    assert warnings(md)
