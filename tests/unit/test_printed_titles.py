from __future__ import annotations

import fitz
import pytest

from kb.converter.config import ConvertConfig
from kb.converter.pipeline import PDFConverter
from kb.converter.pipeline_render_markdown import render_blocks_to_markdown
from kb.converter.post_processing import postprocess_markdown
from kb.converter.printed_titles import printed_emphasis, printed_title


def _row(y, *parts, offset=0):
    x = 60 + offset
    spans = []
    for text, size in parts:
        right = x + len(text) * size / 2
        spans.append(dict(text=text, size=size, font="Roman", flags=4, origin=(x, y),
                          bbox=(x, y - size, right, y + 2)))
        x = right + .2
    return dict(spans=spans, dir=(1, 0), bbox=(60 + offset, y - max(s for _, s in parts), x, y + 2))


def _title():
    return [_row(87, ("L", 16), ("ONG", 12.8), ("-T", 16), ("ERM", 12.8),
                 (" S", 16), ("PACE", 12.8), ("-T", 16), ("IME", 12.8)),
            _row(108, ("M", 16), ("ODELS FOR", 12.8), (" 12", 16), ("X", 12.8),
                 ("12 H", 16), ("IGH", 12.8), ("-R", 16), ("ESOLUTION", 12.8), (" D", 16), ("ATA", 12.8))]


def test_small_caps_remain_one_searchable_heading_with_dimensions_and_hyphens(tmp_path):
    converter = PDFConverter(ConvertConfig(
        pdf_path=tmp_path / "in.pdf", out_dir=tmp_path, translate_zh=False,
        start_page=0, end_page=-1, skip_existing=False, keep_debug=False, llm=None,
    ))
    title = _title()
    stamp = "arXiv:2019.12345v1  [physics.ao-ph]  21 Dec 2021"
    rows = [title, [_row(152, ("A P", 10), ("REPRINT", 8))],
            [_row(185, (stamp, 10))], [_row(210, ("May 25, 2021", 10))]]
    data = {"blocks": [dict(lines=lines, bbox=(60, lines[0]["bbox"][1], 504, lines[-1]["bbox"][3]))
                       for lines in rows]}
    with fitz.open() as doc:
        page = doc.new_page(width=612, height=792)
        blocks = converter._extract_text_blocks(page, page_index=0, body_size=10, tables=[],
                                                visual_rects=[], assets_dir=tmp_path, page_dict=data)
        assert all(not b.is_math for b in blocks)
        md = render_blocks_to_markdown(converter, blocks, 0, page=page, allow_llm_calls=False)
    text = postprocess_markdown("<!-- kb_page: 1 -->\n\n" + md)
    assert "# Long-Term Space-Time Models for 12x12 High-Resolution Data\n" in text
    assert "A Preprint" in text and not any("Preprint" in s for s in text.splitlines() if s.startswith("#"))
    assert " ".join(stamp.split()) in text and "May 25, 2021" in text and "$" not in text


def test_keep_first_document_title_but_not_author_lines():
    title = "# Urban Climate Models for Global Water Quality"
    content = f"<!-- kb_page: 1 -->\n\n{title}\n\nPeter Allen, Ann Lee, Emma Oliver\n\n## Abstract\n"
    actual = postprocess_markdown(content)
    assert title in actual and "Peter Allen" not in actual


@pytest.mark.parametrize("field,value", [
    ("origin", (69, 90)), ("bbox", (93, 77, 110, 89)), ("font", "Symbol"),
    ("flags", 1), ("text", "2"), ("size", 14),
])
def test_small_caps_do_not_absorb_scripts_or_separate_columns(field, value):
    title = _title()
    title[0]["spans"][1][field] = value
    assert not printed_title(title, 792, 10)


def test_emphasized_word_boundaries_need_evidence_and_matching_baselines():
    line = _row(410, ("We use ", 10), ("Cli", 10), ("mate and ", 10), ("Wea", 10),
                ("ther patterns to measure trends.", 10))
    for i in (1, 3):
        line["spans"][i].update(font="Italic", flags=6)
    spellings = frozenset({"Climate", "Weather"})
    assert printed_emphasis(line, 792, spellings) == "We use Climate and Weather patterns to measure trends."
    assert not printed_emphasis(line, 792, frozenset({"Climate"}))
    line["spans"][1]["origin"] = (120, 415)
    assert not printed_emphasis(line, 792, spellings)


def test_first_page_contact_grid_is_not_split_into_starred_equations(tmp_path):
    converter = PDFConverter(ConvertConfig(
        pdf_path=tmp_path / "in.pdf", out_dir=tmp_path, translate_zh=False,
        start_page=0, end_page=-1, skip_existing=False, keep_debug=False, llm=None,
    ))
    grid = []
    for name, offset in (("René Voss", 0), ("Jane Allen", 130)):
        grid.append(_row(138, (name, 10), ("∗", 7), offset=offset))
        grid.append(_row(150, (f"contact{offset}@example.org", 10), offset=offset))
    address = [_row(138, ("∗Research Lab", 10), offset=280), _row(150, ("San Luis, CA 90000, USA", 10), offset=280)]
    data = {"blocks": [dict(lines=grid, bbox=(60, 128, 345, 152)), dict(lines=address, bbox=(340, 128, 480, 152)),
                       dict(lines=[_row(240, ("X = A ∗ B", 10))], bbox=(60, 230, 125, 242))]}
    with fitz.open() as doc:
        page = doc.new_page(width=612, height=792)
        blocks = converter._extract_text_blocks(page, page_index=0, body_size=10, tables=[],
                                                visual_rects=[], assets_dir=tmp_path, page_dict=data)
        assert not any("Voss" in b.text or "Allen" in b.text or "Research Lab" in b.text for b in blocks)
        assert any(b.is_math and "A" in b.text and "B" in b.text for b in blocks)


def test_contact_filter_requires_a_whole_grid_and_an_aligned_marked_address():
    from kb.converter.printed_titles import contact_blocks

    grid = [_row(125, (name, 10)) if "@" not in name else _row(137, (name, 10))
            for name in ("Alice Richards∗", "alice@example.org", "Eli Chao∗", "eli@example.org")]
    address = [_row(125, ("∗Example Research", 10)), _row(137, ("Portland, OR 97201", 10))]
    assert contact_blocks([{"lines": address}], 792) == set()
    assert contact_blocks([{"lines": grid[:-1]}, {"lines": address}], 792) == set()
    assert contact_blocks([{"lines": grid}, {"lines": address}], 792) == {0, 1}
    assert contact_blocks([{"lines": grid}, {"lines": [_row(125, ("∗X + Y", 10)), address[1]]}], 792) == {0}
    assert contact_blocks([{"lines": grid}, {"lines": [address[0], _row(148, ("Portland, OR 97201", 10))]}], 792) == {0}
    assert not contact_blocks([{"lines": grid}], 260)
