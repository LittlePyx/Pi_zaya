from __future__ import annotations

import fitz
import pytest

from kb.chunking import chunk_markdown
from kb.converter.config import ConvertConfig
from kb.converter.models import TextBlock
from kb.converter.pdf_formula_regions import clean_margin, formula_regions
from kb.converter.pipeline import PDFConverter
from kb.converter.pipeline_render_markdown import render_blocks_to_markdown
from kb.converter.quality_center import quality_center_summary
from kb.converter.quality_repair import conversion_repair_strategy_for_issue
from kb.equation_images import PrintedEquation, image_diagnostics, printed_equation
from kb.source_blocks import build_source_blocks


def _fixture(doc, monkeypatch, fault=""):
    page = doc.new_page(width=360, height=300)
    blocks = [TextBlock(text="A complete neighboring sentence remains above.", bbox=(24, 29, 225, 45))]
    lines = []
    for i, text in enumerate(["ˆ", "C", "X", "x", "=", "ˆ", "Y", "i", "(A.9)"]):
        y = 67 if i in (0, 1, 5) else 78 if i == 7 else 71
        x = 34 + i * 21
        box = (x, y-10, x + 18, y+2)
        face = "CMEX10" if text in ("X", "Y") and fault != "font" else "CMR10"
        if fault == "second" and i == 1:
            text = "(2)"
        lines.append(dict(bbox=box, dir=(1, 0), spans=[dict(font=face, size=10, text=text)]))
        blocks.append(TextBlock(bbox=box, is_math=i in (1, 2, 4, 6, 7), is_code=fault == "code" and i == 3,
                                text=text))
        page.insert_text((x, y), "x" if text == "ˆ" else text, fontsize=8)
    blocks.append(TextBlock(text="The neighboring paragraph remains below.", bbox=(24, 93, 225, 105)))
    if fault == "overlay":
        lines.append(dict(bbox=(62, 61, 100, 74), dir=(1, 0), spans=[dict(font="Times", size=10, text="Text")]))
    if fault == "column":
        lines.append(dict(bbox=(200, 57, 312, 80), dir=(1, 0), spans=[]))
    if fault == "rotated":
        page.set_rotation(90)
    if fault == "caption":
        blocks[-1].bbox = (132, 78, 258, 98)
        blocks[-1].is_caption = True
    monkeypatch.setattr("kb.converter.pdf_formula_regions.get_pdf_text",
                        lambda *a, **kw: {"blocks": [dict(lines=lines)]})
    return page, blocks


def _render(page, blocks, target):
    conv = PDFConverter(ConvertConfig(pdf_path=target/"test.pdf", out_dir=target, start_page=0,
                                     translate_zh=False, end_page=-1, keep_debug=False, skip_existing=False,
                                     llm=None, speed_mode="no_llm"))
    return render_blocks_to_markdown(conv, blocks, 2, page=page, assets_dir=target/"assets", allow_llm_calls=False)


def test_only_certified_blocks_become_a_clean_source_crop(tmp_path, monkeypatch):
    monkeypatch.delenv("KB_PDF_SAFE_COMPLEX_FALLBACK", raising=False)
    with fitz.open() as doc:
        page, blocks = _fixture(doc, monkeypatch)
        interval = formula_regions(page, blocks)[1]
        assert (interval.start, interval.stop, interval.label) == (1, 10, "A.9")
        md = _render(page, blocks, tmp_path)
        assert md.split() and "original PDF" in md
        assert md.strip().startswith(blocks[0].text) and md.strip().endswith(blocks[-1].text)
        pix = fitz.Pixmap(str(tmp_path/"assets/page_3_eq_1.png"))
        assert clean_margin(pix)
        page.draw_line((10, 67), (250, 67))
        assert not clean_margin(page.get_pixmap(clip=interval.clip, dpi=240))
        for mode in ["clipped", "disabled"]:
            if mode == "disabled":
                monkeypatch.setenv("KB_PDF_SAFE_COMPLEX_FALLBACK", "0")
            result = _render(page, blocks, tmp_path/mode)
            assert "original PDF" not in result and "(A.9)" in result


@pytest.mark.parametrize("fault", ["font", "second", "rotated", "caption", "code", "column", "overlay"])
def test_ambiguous_region_keeps_the_source_blocks(monkeypatch, fault):
    with fitz.open() as doc:
        page, blocks = _fixture(doc, monkeypatch, fault)
        assert not formula_regions(page, blocks)


@pytest.mark.parametrize("tag", ["13", "A.13", "13a", "13b", ""])
def test_image_remains_an_equation_in_both_indices_and_never_borrows_a_figure(tag):
    item = PrintedEquation(2, tag, "page_2_eq_1.png")
    image = item.markdown()
    assert printed_equation(image, 2) == item
    assert printed_equation(image, 3) is None
    assert printed_equation(image.replace("./assets", "../assets"), 2) is None
    md = f"<!-- kb_page: 2 -->\n\nFigure 3. Reference plot\n\n{image}\n"
    caption, chunk = chunk_markdown(md, source_path="source.md", overlap=0)
    assert caption["text"] == "Figure 3. Reference plot" and "equation_assets" not in caption["meta"]
    assert chunk["text"] == item.locator()
    assert item.locator() in chunk["text"] and "assets" not in chunk["text"]
    meta = chunk["meta"]
    assert meta["page_start"] == 2 and meta["equation_assets"] == [item.asset]
    assert meta["conversion_fallback_kinds"] == ["equation_image"]
    assert meta.get("equation_numbers", []) == ([13] if tag == "13" else [])
    paragraph, equation = build_source_blocks(md, doc_id="paper")
    assert paragraph["kind"] == "paragraph"
    assert equation["kind"] == "equation" and equation["asset_name"] == item.asset
    assert equation.get("number", 0) == item.number and equation.get("equation_tag", "") == tag
    assert not equation.get("paper_figure_number")
    if tag == "A.13":
        assert "Equation (A.13)" in equation["text"] and not item.number


def test_review_points_to_printed_pages_and_does_not_promise_automatic_transcription():
    image = PrintedEquation(8, "2", "page_8_eq_1.png").markdown()
    assert image_diagnostics("<!-- kb_page: 5 -->\n" + image) == {}
    assert image_diagnostics("<!-- kb_page: 8 -->\n~~~\n" + image + "\n~~~") == {}
    source = image_diagnostics("<!-- kb_page: 8 -->\n" + image)
    assert source == {"printed_equation_images": 1, "printed_equation_pages": [8]}
    code = "printed_equation_images"
    rule = conversion_repair_strategy_for_issue(code)
    assert rule["action"] == "review" and not rule["safe"] and not rule["strategies"]
    for action in ("none", "autofix", "reconvert"):
        result = quality_center_summary(dict(repair_plan=dict(action=action, issue_codes=[code]),
                                             source_quality=source))
        assert "第 8 页" in result["badges"][0] and "原图" in result["message"]
        if action == "autofix":
            assert "部分" in result["action_label"]
        else:
            assert result["action"] != "none"


def test_location_text_is_never_stored_or_returned_as_the_printed_math(tmp_path, monkeypatch):
    from kb import paper_guide_answer_post_runtime as guide
    from kb.converter.structured_indices import rebuild_structured_indices_for_markdown
    from kb.direct_question_evidence import direct_question_evidence_hits

    md = tmp_path / "sample.md"
    item = PrintedEquation(7, "12", "page_7_eq_2.png")
    md.write_text("<!-- kb_page: 7 -->\n\n# Method\n\n" + item.markdown(), encoding="utf-8")
    monkeypatch.setattr(guide, "_resolve_paper_guide_md_path", lambda *a, **kw: md)
    question = "Please explain equation (12) and point me to the formula."
    for rebuild in [False, True]:
        if rebuild:
            rebuild_structured_indices_for_markdown(md)
            row, = guide.load_paper_guide_equation_index(md)
            assert row["equation_number"] == 12 and row["page_start"] == 7
            assert row["evidence_status"] == "image_only" and row["asset_name"] == item.asset
            assert not row["equation_markdown"] and not row["normalized_tex"]
            assert row["locate_anchor"] == item.locator()
        rec = guide._resolve_exact_equation_support_from_source("sample.pdf", prompt=question, db_dir=tmp_path)
        assert rec["equation_evidence_status"] == "image_only"
        assert rec["equation_asset_name"] == item.asset and rec["equation_markdown"] == ""
        answer, proof = guide._build_exact_equation_support_answer(rec)
        assert proof[0]["claim_type"] == "formula_location_claim" and item.locator() not in answer
        hit, = direct_question_evidence_hits(md, question)
        assert hit["meta"]["cite_policy"] == "locate_only" and hit["meta"]["asset_name"] == item.asset
        assert not direct_question_evidence_hits(md, "Explain equation (2).")


def _aligned_limits(doc, monkeypatch):
    page = doc.new_page(width=500, height=460)
    rows, blocks = [], []
    brace = "\uf8fc\uf8f4\uf8fd\uf8f4\uf8fe"
    for box, t in [
        ((40, 50, 110, 62), "X = 0.2"),
        ((40, 70, 110, 82), "Y < 0.1"),
        ((112, 48, 119, 84), brace),
        ((122, 61, 193, 73), "95% combined"),
        ((280, 54, 475, 66), "The adjacent column must remain intact."),
        ((226, 61, 253, 73), "(7a)"),
    ]:
        span = dict(bbox=box, text=t, font="ABCXYZ+txex" if t == brace else "CMR10", size=9)
        rows.append(dict(bbox=box, dir=(1, 0), spans=[span]))
        blocks.append(TextBlock(text=t, bbox=box, is_math=t == brace))
        page.insert_text((box[0], box[3] - 2), "}" if t == brace else t, fontsize=8)
    monkeypatch.setattr("kb.converter.pdf_formula_regions.get_pdf_text",
                        lambda *a, **kw: {"blocks": [dict(lines=rows)]})
    return page, blocks, rows


def test_number_after_next_column_owns_only_its_own_blocks(tmp_path, monkeypatch):
    monkeypatch.delenv("KB_PDF_SAFE_COMPLEX_FALLBACK", raising=False)
    with fitz.open() as doc:
        page, blocks, _ = _aligned_limits(doc, monkeypatch)
        region = formula_regions(page, blocks)[0]
        assert region.members == (0, 1, 2, 3, 5) and region.label == "7a"
        md = _render(page, blocks, tmp_path)
        assert md.strip().endswith(blocks[4].text)
        assert md.count("Equation (7a) from the original PDF") == 1 and "0.2" not in md
        assert (tmp_path / "assets/page_3_eq_1.png").is_file()


@pytest.mark.parametrize("break_proof", [
    lambda b, r: r[2]["spans"][0].update(font="Times"),
    lambda b, r: r[2]["spans"][0].update(text="\uf8fc\uf8f4\uf8fd\uf8fe"),
    lambda b, r: r[0]["spans"][0].update(text="See also"),
    lambda b, r: r[3]["spans"][0].update(text="Something else"),
    lambda b, r: r[3]["spans"][0].update(text="95% were excluded from the initial comparison."),
    lambda b, r: r[5]["spans"][0].update(text="(7ab)"),
    lambda b, r: r[5].update(dir=(0, 1)),
    lambda b, r: r.append(r[5]),
    lambda b, r: setattr(b[0], "heading_level", 2),
    lambda b, r: setattr(b[0], "is_table", True),
    lambda b, r: setattr(b[4], "bbox", (249, 54, 475, 66)),
])
def test_grouped_limits_reject_ambiguous_or_overlapping_material(monkeypatch, break_proof):
    with fitz.open() as doc:
        page, blocks, rows = _aligned_limits(doc, monkeypatch)
        break_proof(blocks, rows)
        assert not formula_regions(page, blocks)


def test_compact_cases_require_a_named_brace_both_rows_and_unique_tag(monkeypatch):
    with fitz.open() as doc:
        page = doc.new_page(width=500, height=460)
        rows = []
        for box, value in [
            ((40, 55, 74, 65), "Y = g"),
            ((78, 42, 95, 55), '" 16'),
            ((78, 62, 95, 74), "8g"),
            ((97, 47, 106, 57), "#"),
            ((108, 56, 114, 65), "×"),
            ((116, 49, 122, 59), "("),
            ((124, 50, 175, 60), "3/4 alpha,"),
            ((124, 61, 175, 71), "2/3 beta,"),
            ((235, 56, 254, 66), "(12)"),
        ]:
            span = dict(bbox=box, text=value, font="txex" if value == "(" else "CMR10",
                        origin=(box[0], box[1] + 1), size=10)
            rows.append(dict(bbox=box, dir=(1, 0), spans=[span]))
        blocks = [
            TextBlock(text="Y = g", bbox=rows[0]["bbox"]),
            TextBlock(text='" 16', bbox=rows[1]["bbox"]),
            TextBlock(text="# × ( 3/4 alpha, 2/3 beta, (12)", bbox=(97, 47, 254, 71), is_math=True),
            TextBlock(text="8g", bbox=rows[2]["bbox"]),
        ]
        monkeypatch.setattr("kb.converter.pdf_formula_regions.get_pdf_text",
                            lambda *a, **kw: {"blocks": [dict(lines=rows)]})
        glyph = [("(", ("txex", 116, 50), "parenleftBigg")]
        monkeypatch.setattr("kb.converter.pdf_delimiters._named_glyphs", lambda *a: glyph)
        assert not formula_regions(page, blocks)
        glyph[0] = ("(", ("txex", 116, 50), "braceleftBigg")
        assert formula_regions(page, blocks)[0].label == "12"
        rows.append(rows[-1])
        assert not formula_regions(page, blocks)
        rows.pop()
        assert not formula_regions(page, blocks + [TextBlock(text="Adjacent prose", bbox=(255, 54, 410, 65))])
        rows[7]["spans"][0]["text"] = "an unrelated measurement"
        assert not formula_regions(page, blocks)


@pytest.mark.parametrize("fault", ["", "unverified", "missing_rule", "table", "prose", "rotated", "wrong_value", "extra"])
def test_fraction_crop_requires_all_delimiters_bars_and_independent_condition(monkeypatch, tmp_path, fault):
    with fitz.open() as doc:
        page = doc.new_page(width=560, height=260)
        blocks = []
        rows = []
        for text, box in [
            (" ! r", (32, 82, 68, 92)), ("km", (39, 96, 63, 106)), ("! 0.4", (70, 80, 82, 92)),
            ("= 5.0 ± 0.1", (87, 90, 145, 100)), ("(90 %, red", (155, 84, 206, 94)),
            ("+blue).", (155, 95, 194, 105)), ("(24)", (244, 89, 264, 99)),
        ]:
            page.insert_text((box[0], box[3]-2), text, fontsize=7)
            if len(rows) < 4:
                blocks.append(TextBlock(text=text, bbox=box, is_table=fault == "table" and not blocks))
            if fault == "wrong_value" and text.startswith("="):
                text = "Adjacent words"
            row = _raw_row(text, box)
            if box[0] == 32:
                row["spans"] = [_raw_row(" ", (32, 82, 37, 92))["spans"][0],
                                _raw_row("r", (40, 82, 52, 92))["spans"][0]]
            rows.append(row)
        blocks.append(TextBlock(text="(90 %, red +blue). (24)", bbox=(155, 84, 264, 105)))
        if fault == "extra":
            rows.append(_raw_row("other", (73, 77, 119, 85)))
        if fault == "prose":
            blocks.append(TextBlock(text="Other text.", bbox=(48, 97, 69, 107)))
        if fault == "rotated":
            page.set_rotation(90)
        if fault != "missing_rule":
            page.draw_line((37, 94), (68, 94), width=.65)
        names = [("!", ("txex", 70, 83), "parenrightBigg")]
        if fault != "unverified":
            names.append((" ", ("txex", 32, 83), "parenleftBigg"))
        monkeypatch.setattr("kb.converter.fraction_regions._named_glyphs", lambda *a: names)
        monkeypatch.setattr("kb.converter.pdf_formula_regions.get_pdf_text",
                            lambda *a, **kw: {"blocks": [dict(lines=rows)]})
        regions = formula_regions(page, blocks)
        if fault:
            assert not regions
            return
        assert regions[0].members == (0, 1, 2, 3, 4) and regions[0].label == "24"
        assert "![Equation (24) from the original PDF]" in _render(page, blocks, tmp_path)


def _raw_row(text, bbox):
    return dict(dir=(1, 0), bbox=bbox,
                spans=[dict(text=text, bbox=bbox, size=10, origin=(bbox[0], bbox[3]-2))])
