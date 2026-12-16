from __future__ import annotations

from types import SimpleNamespace

import fitz
import pytest

from kb.converter import pdf_delimiters as subject
from kb.converter.md_analyzer import MarkdownAnalyzer
from kb.converter.quality_center import quality_center_summary
from kb.converter.quality_repair_planning import plan_conversion_quality_repair


PAGE = "<!-- kb_page: 1 -->\n"


def _page(monkeypatch, *, second="parenrightBig", fault=""):
    origins = [(70, 40), (105, 40)]
    trace = [(0xfffd, 2, origins[0], ()), (0xfffd, 1, origins[1], ())]
    if fault == "duplicate":
        trace.append(trace[1])
    if fault == "not_cid":
        trace[1] = (ord("b"), 1, origins[1], ())
    if fault == "different_origin":
        trace[1] = (0xfffd, 1, (105, 41), ())
    if fault == "gid":
        trace[1] = (0xfffd, -1, origins[1], ())
    fonts = [(7, "pfa", "Type1", "ABCDEF+CMEX10", "F1", "")]
    if fault == "ambiguous_font":
        fonts.append((8, "pfa", "Type1", "ABCABC+CMEX10", "F2", ""))
    chars = [{"origin": xy, "c": c} for xy, c in zip(origins, "\x00\x01")]
    spans = [{"font": "CMEX10", "chars": chars}]
    page = SimpleNamespace(
        get_text=lambda *a, **k: {"blocks": [{"lines": [{"spans": spans}]}]},
        get_texttrace=lambda: [{"font": "CMEX10", "chars": trace}],
        get_fonts=lambda: fonts,
        parent=SimpleNamespace(extract_font=lambda xref: ("CMEX10", "pfa", "Type1", b"test")),
    )
    monkeypatch.setattr(fitz, "Font", lambda **kwargs: SimpleNamespace(this="font", glyph_count=3))
    monkeypatch.setattr(fitz.mupdf, "fz_get_glyph_name2", lambda f, gid: {2: "parenleftbigg", 1: second}[gid])
    return page


def test_verified_codes_follow_glyph_names_at_original_locations_and_are_idempotent(monkeypatch):
    doc = [_page(monkeypatch)]
    md = PAGE + "An expression.\n\n$$\n\\log\x00v\x01\n$$\n"
    result = subject.restore_pdf_delimiters(md, doc)
    assert result == PAGE + "An expression.\n\n$$\n\\log(v)\n$$\n"
    assert subject.restore_pdf_delimiters(result, doc) == result


@pytest.mark.parametrize("fault", ["ambiguous_font", "duplicate", "not_cid", "different_origin", "gid"])
def test_unresolved_codes_keep_their_identity_as_visible_controls(monkeypatch, fault):
    doc = [_page(monkeypatch, fault=fault)]
    assert subject.restore_pdf_delimiters(PAGE + "x\x01", doc) == PAGE + "x␁"


@pytest.mark.parametrize("glyph", ["a24", "C6", "parenleftunknown", "vextendsingle", "", "bracketrightBigg.alt"])
def test_font_drawing_strokes_and_unknown_names_never_supply_delimiters(monkeypatch, glyph):
    assert subject.restore_pdf_delimiters(PAGE + "\x01x", [_page(monkeypatch, second=glyph)]) == PAGE + "␁x"


def test_never_guess_across_pages_or_excess_occurrences(monkeypatch):
    rows = {1: [("\x01", "]")], 2: [("\x01", "]"), ("\x01", ")")], 3: [("\x01", ")")]}
    monkeypatch.setattr(subject, "_glyphs", lambda p, wanted: rows[p])
    md = PAGE + "abc\x01\n<!-- kb_page: 2 -->\nxyz\x01\n<!-- kb_page: 3 -->\n\x01\x01"
    assert subject.restore_pdf_delimiters(md, [1, 2, 3]) == (
        PAGE + "abc]\n<!-- kb_page: 2 -->\nxyz␁\n<!-- kb_page: 3 -->\n␁␁"
    )
    assert subject.restore_pdf_delimiters(md + "\n" + PAGE, [1, 2, 3]) == md + "\n" + PAGE


@pytest.mark.parametrize("literal", [
    "    \x00x", "\x60a\x00\x60", "\x60\x60\x60\n\x00\n\x60\x60\x60", "| a | \x00 |",
    "[a](#b\x00)", "[a]\x00link)", "\x02" + "21\x03", "!\x02plot\x03(t.png)", "<a href='\x00'>",
])
def test_tables_code_and_links_stay_literal_and_new_links_cannot_appear(monkeypatch, literal):
    monkeypatch.setattr(subject, "_glyphs", lambda *a: [("\x00", "("), ("\x02", "["), ("\x03", "]")])
    assert subject.restore_pdf_delimiters(PAGE + literal, [1]) == PAGE + literal


def test_glyph_review_includes_source_pages_without_promising_an_automatic_repair():
    md = PAGE + "␘␘\nUnidentified ␘\n<!-- kb_page: 4 -->\na\x02"
    diag = subject.glyph_diagnostics(md, None)
    assert diag == {"unresolved_pdf_glyphs": 4, "unresolved_pdf_glyph_pages": [1, 4], "source_verified_delimiters": 0}
    assert [issue.line_number for issue in MarkdownAnalyzer().analyze(md) if issue.category == "glyph"] == [2, 5]
    plan = plan_conversion_quality_repair(["unresolved_pdf_glyphs"])
    assert plan["action"] == "review" and not plan["autofix_issue_codes"]
    view = quality_center_summary({"repair_plan": plan, "source_quality": diag})
    assert "1、4" in view["message"] and "占位符" in view["message"]
    assert any("1、4" in badge for badge in view["badges"])


def test_missing_source_and_unknown_page_preserve_original_controls(monkeypatch):
    doc = [_page(monkeypatch)]
    monkeypatch.delattr(fitz.mupdf, "fz_get_glyph_name2")
    for md in ("\x00", PAGE + "\x00", "<!-- kb_page: 2 -->\n\x00"):
        assert subject.restore_pdf_delimiters(md, doc) == md


def test_malformed_font_does_not_interrupt_other_pages(monkeypatch):
    def broken_font(page, wanted):
        if page == 1:
            raise Exception("native font parser failed")
        return [("\x01", ")")]

    monkeypatch.setattr(subject, "_glyphs", broken_font)
    md = PAGE + "\x01\n<!-- kb_page: 2 -->\n\x01"
    assert subject.restore_pdf_delimiters(md, [1, 2]) == md[:-1] + ")"


def test_oracle_does_not_use_runtime_glyph_names_or_an_ambiguous_declaration():
    from tools.research_qa.audit_pdf_delimiters import _declared, compare

    data = (b"/Encoding 256 array\ndup 0 /parenleftbig put\ndup 1 /parenrightbig put\n"
            b"dup 1 /bracketrightbig put\nreadonly def\neexec\ndup 2 /braceleftbig put")
    assert _declared(data) == {0: "("}
    before = "$$\n\x00x\x01\n$$"
    printed = {"\x00": ["("], "\x01": [""]}
    after = "$$\n(x␁\n$$"
    report = compare(before, after, printed, 1)
    assert (report["edited_blocks"], report["verified"], report["unresolved"]) == (1, 1, 1)
    for invalid in [before, after.replace("(", "["), after.replace("␁", ")"), after.replace("x", "y")]:
        with pytest.raises(ValueError):
            compare(before, invalid, printed, 1)


def test_review_pages_stay_visible_when_other_repairs_are_available():
    plan = plan_conversion_quality_repair(["analyzer_warnings", "unresolved_pdf_glyphs"])
    source = {
        "document_type": "research_article", "source_pdf_available": True, "pdf_page_count": 19,
        "page_alignment_confidence": "high", "unresolved_pdf_glyphs": 4, "unresolved_pdf_glyph_pages": [15],
    }
    view = quality_center_summary({"repair_plan": plan, "source_quality": source, "auto_repair": {"applied": ["other"]}})
    assert plan["autofix_issue_codes"] == ["analyzer_warnings"]
    assert plan["review_issue_codes"] == ["unresolved_pdf_glyphs"] and "review" in plan["reason"]
    assert view["action"] == "autofix" and "部分" in view["action_label"]
    assert "第 15 页" in view["message"] and "占位符" in view["message"]
    # LibraryFileQualityLine only displays four badges.
    assert any("第 15 页" in badge for badge in view["badges"][:4])


def test_different_review_and_reconversion_actions_do_not_hide_manual_checks():
    plan = plan_conversion_quality_repair(["stray_inline_math", "out_of_order_sections"])
    view = quality_center_summary({"repair_plan": plan})
    assert view["status"] == "autofix" and "部分" in view["action_label"]
    assert "核对" in view["message"] and "章节" in view["message"]
    plan = plan_conversion_quality_repair(["unresolved_pdf_glyphs"])
    source = {"source_text_loss": True, "unresolved_pdf_glyph_pages": [7, 11]}
    view = quality_center_summary({"repair_plan": {**plan, "action": "reconvert"}, "source_quality": source})
    assert view["status"] == "reconvert" and view["severity"] == "error"
    assert "重新转换" in view["message"] and "7、11" in view["message"]
    view = quality_center_summary({"repair_plan": {**plan, "action": "none"}})
    assert view["status"] == "review" and "占位符" in view["message"]


@pytest.mark.parametrize("fault", ["", "ambiguous_font", "duplicate", "not_cid", "different_origin", "gid"])
def test_a_text_style_sum_is_tied_to_one_real_cid_at_its_origin(monkeypatch, fault):
    page = _page(monkeypatch, second="summationtext", fault=fault)
    assert subject.inline_sums(page, [{"text": "\x01"}]) == (set() if fault else {("CMEX10", 105, 40)})
    assert not subject.inline_sums(_page(monkeypatch, second="summationdisplay"), [{"text": "\x01"}])
