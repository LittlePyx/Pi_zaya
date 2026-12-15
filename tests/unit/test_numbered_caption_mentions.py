from __future__ import annotations

import pytest

from kb.caption_mentions import narrative_mention
from kb.converter.heuristics import _is_caption_like_text
from kb.converter.page_table_fallback import inject_table_image_fallbacks
from kb.converter.post_processing import postprocess_markdown
from kb.source_blocks import build_source_blocks
from kb.table_index import table_chunks_from_markdown


_GRID = "| Sample | Rate |\n| --- | --- |\n| E | 0.56 |\n| F | 0.62 |"


@pytest.mark.parametrize("text", [
    "Figure 1 shows the sampling pattern.", "Table  4  provides further information.",
    "Fig. 5 complements our earlier results.", "*Table 6 lists additional examples.*",
])
def test_sentence_subjects_keep_their_text_without_becoming_captions(text):
    assert narrative_mention(text)
    assert not _is_caption_like_text(text)
    out = postprocess_markdown("<!-- kb_page: 4 -->\n\n" + text)
    assert "**" not in out and "<!-- kb_page: 4 -->" in out and text.strip("*").split()[-1] in out


@pytest.mark.parametrize("text", [
    "Table 1: Response time.", "Table 1 | Response time.", "Table 1. shows a result.",
    "Table 3 Highlights of the simulation", "Table 4 continued", "Figure 3. Distribution of scores.",
])
def test_explicit_caption_labels_and_continuations_stay_intact(text):
    assert not narrative_mention(text)
    assert _is_caption_like_text(text)


def test_prose_alone_cannot_trigger_a_table_screenshot(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("A narrative mention cannot trigger a screenshot search")

    monkeypatch.setattr("kb.converter.page_table_fallback.detect_table_rects_for_fallback", fail)
    text = "*Table 4 provides results in the appendix.*"
    assert inject_table_image_fallbacks(text, page=object(), page_index=1,
                                        pdf_path=tmp_path / "a.pdf", assets_dir=tmp_path) == text


@pytest.mark.parametrize(("nearby", "grid"), [
    ("Table 3 lists other cases.", _GRID),
    ("See Table 3 for the remaining cases.", _GRID),
    ("参见表 3 中的数值。", _GRID),
    ("第 4 组的数值如下。", _GRID),
    ("These are the controls.", _GRID.replace("| E |", "| See Table 2 |")),
])
def test_prose_alone_cannot_supply_an_authored_number_to_an_adjacent_grid(nearby, grid):
    md = "<!-- kb_page: 5 -->\n\n" + nearby + "\n\n" + grid
    rows = table_chunks_from_markdown(md, source_path="source.md", schema_version=1)
    assert rows and all(not h["meta"]["table_number"] and not h["meta"]["table_caption"] for h in rows)


def test_distant_old_label_cannot_displace_explicit_matching_caption_below_grid():
    md = "<!-- kb_page: 1 -->\n\n**Table 6.** provides more details.\n\n"
    md += "<!-- kb_page: 2 -->\n\nOther material.\n\n<!-- kb_page: 3 -->\n\n"
    md += _GRID + "\n\n**Table 6.** Evaluation scores.\n\n"
    md += "**Table 7.** Other metrics.\n\n" + _GRID
    tables = [b for b in build_source_blocks(md, doc_id="a") if b["kind"] == "table"]
    assert [(b["number"], b["caption_text"]) for b in tables] == [
        (6, "Table 6. Evaluation scores."), (7, "Table 7. Other metrics."),
    ]


@pytest.mark.parametrize("gap", [1, 28, 29, 30, 35, 40])
def test_previous_page_without_a_grid_cannot_take_the_next_pages_explicit_caption(gap):
    md = "<!-- kb_page: 5 -->\n\n**Table 3.** Unstructured data.\n\n" + "Long notes.\n\n" * gap
    md += "<!-- kb_page: 6 -->\n\n**Table 4.** Experimental data.\n\n" + "Caption notes.\n\n" * 6
    md += _GRID + "\n\n**Table 5.** Next table.\n\n" + _GRID
    rows = [h["meta"] for h in table_chunks_from_markdown(md, source_path="p.md", schema_version=1)
            if h["meta"]["structured_kind"] == "table_row"]
    assert [(m["page_start"], m["table_number"], m["table_caption"]) for m in rows] == (
        [(6, 4, "Table 4. Experimental data.")] * 2 + [(6, 5, "Table 5. Next table.")] * 2
    )


def test_consecutive_captions_across_a_page_break_retain_order():
    md = "<!-- kb_page: 5 -->\n\n**Table 3.** First.\n\n<!-- kb_page: 6 -->\n\n**Table 4.** Second.\n\n"
    tables = [b for b in build_source_blocks(md + _GRID + "\n\n" + _GRID, doc_id="a") if b["kind"] == "table"]
    assert [b["number"] for b in tables] == [3, 4]


def test_nearby_caption_can_span_a_page_and_leaves_the_next_caption_for_its_grid():
    md = "<!-- kb_page: 1 -->\n\n**Table 1.** First heading.\n\n<!-- kb_page: 2 -->\n\n"
    md += _GRID + "\n\n**Table 2.** Second heading.\n\n" + _GRID
    tables = [b for b in build_source_blocks(md, doc_id="a") if b["kind"] == "table"]
    assert [b["caption_text"] for b in tables] == ["Table 1. First heading.", "Table 2. Second heading."]


@pytest.mark.parametrize("text", [
    "Figure 16 shows how A_{p} and Σ₀ − 1 vary, which",
    "Table 1 compares α=2 with α=4.",
])
def test_numbered_subject_with_symbols_remains_prose_instead_of_a_display_equation(text):
    from kb.converter.page_line_classification import looks_like_mixed_math_prose_line

    assert not _is_caption_like_text(text)
    assert looks_like_mixed_math_prose_line(text)
    assert not looks_like_mixed_math_prose_line("A_{p} = Σ₀ − 1")
