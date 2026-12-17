"""Numbered measurements retain the value, conditions, direction and exact page."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import fitz
import pytest

from kb.converter.measured_displays import PrintedEstimates, estimate_tag
from kb.converter.post_processing import postprocess_markdown
from kb.converter.structured_indices import _build_equation_index_payload
from kb.pdf_passage_geometry import passage_geometry
from kb.source_blocks import build_source_blocks, extract_equation_number, is_display_equation_block


def _span(x, y, w, text, size=10, font="Times"):
    return dict(text=text, size=size, font=font, origin=(x, y), bbox=(x, y-.7*size, x+w, y+.2*size))


def _line(*spans):
    box = fitz.Rect()
    for s in spans:
        box.include_rect(s["bbox"])
    return dict(dir=(1, 0), spans=list(spans), bbox=tuple(box))


def _block(*lines):
    box = fitz.Rect()
    for row in lines:
        box.include_rect(row["bbox"])
    return dict(lines=list(lines), bbox=tuple(box))


def _limit(y=42, *, tag="17a", code="X"):
    return [
        _line(_span(20, y-10, 13, code, font="txex")),
        _line(_span(34, y, 5, "t"), _span(39, y+1.5, 4, "i", 7), _span(47, y, 45, "< 0.12 ms")),
        _line(_span(102, y-5, 74, "(95 %, trial A")),
        _line(_span(102, y+5, 45, "+run B).")),
        _line(_span(211, y, 22, f"({tag})")),
    ]


def _proof(monkeypatch, y, name="summationdisplay"):
    def names(page, wanted, **kwargs):
        for row in y:
            if kwargs.get("outlines") is not None:
                kwargs["outlines"][("txex", 20, row-10)] = (0, 1.5)
            yield "X", ("txex", 20, row-10), name
    monkeypatch.setattr("kb.converter.measured_displays._named_glyphs", names)


def test_split_condition_same_block_and_operator_at_its_own_position(monkeypatch):
    lines = _limit() + _limit(65, tag="17b")
    before = deepcopy(lines)
    _proof(monkeypatch, [42, 65])
    reader = PrintedEstimates(None, outlines=True)
    rows = reader.rows(lines)
    assert lines == before
    assert [(r.start, r.stop) for r in rows] == [(0, 5), (5, 10)]
    assert rows[0].text == r"$\sum$ $t_{i}$ < 0.12 ms (95 %, trial A+run B). (17a)"
    assert rows[1].text == rows[0].text[:-2] + "b)"
    assert reader.operator_box(lines[0]["spans"][0]) == (20, 32, 33, 47)
    assert not reader.rows(lines + [_line(_span(20, 80, 57, "Next paragraph."))])
    assert not reader.rows(_limit() + _limit(65, tag="17c"))
    assert not reader.rows(_limit() + _limit(65, tag="18b"))
    _proof(monkeypatch, [42])
    assert not PrintedEstimates(None).rows(lines)
    _proof(monkeypatch, [42, 65], "summationtext")
    assert not PrintedEstimates(None).rows(lines)


@pytest.mark.parametrize("damage", [
    lambda a: a[0]["spans"][0].update(text="P"),
    lambda a: a[1]["spans"][1].update(origin=(39, 42)),
    lambda a: a[1]["spans"][2].update(text="and tests"),
    lambda a: a[2].update(dir=(0, 1)),
    lambda a: a[2]["spans"][0].update(bbox=(140, 32, 217, 39)),
    lambda a: a[3]["spans"][0].update(origin=(102, 70)),
    lambda a: a[3]["spans"][0].update(text="other)."),
    lambda a: a[4]["spans"][0].update(origin=(211, 59)),
    lambda a: a[4]["spans"][0].update(bbox=(98, 34, 126, 43)),
])
def test_never_build_a_measurement_from_a_nearby_line_or_guess_a_glyph(monkeypatch, damage):
    _proof(monkeypatch, [42])
    lines = _limit()
    damage(lines)
    assert not PrintedEstimates(None).rows(lines)


def test_stacked_decimal_limits_and_tightly_aligned_adjacent_conditions():
    page = SimpleNamespace(rect=fitz.Rect(0, 0, 600, 700), rotation=0)
    reader = PrintedEstimates(page)
    a = _block(_line(_span(20, 42, 6, "K"), _span(26.7, 38, 12, "ref", 7)),
               _line(_span(26, 45, 5, "P", 7)),
               _line(_span(41, 42, 22, "= 1.2"), _span(63, 38, 25, "+0.23", 7)),
               _line(_span(63, 45, 25, "−0.17", 7)))
    b = _block(_line(_span(98, 37, 81, "(90 %, trial X")),
               _line(_span(98, 47, 42, "+run Y),")), _line(_span(218, 42, 15, "(9)")))
    original = [a, b]
    saved = deepcopy(original)
    merged, = reader.blocks(original)
    result, = reader.rows(merged["lines"])
    assert result.text == "$K^{ref}_{P}$ = $1.2^{+0.23}_{-0.17}$ (90 %, trial X+run Y), (9)"
    assert saved == original
    assert reader.blocks(original, lambda row: row is b["lines"][1]) == original
    page.rect = fitz.Rect(0, 0, 400, 700)
    assert reader.blocks(original) == original
    page.rect = fitz.Rect(0, 0, 600, 700)
    a["lines"][-1]["spans"][0].update(text="+0.17")
    assert reader.blocks(original) == original


@pytest.mark.parametrize("qty", [
    r"100 $\theta_{\ast}$ = 1.004 ± 0.032",
    r"$z_{a}$ = $-3.12^{+0.13}_{-0.45}$",
    r"$Y^{ref}_{P}$ = $0.42^{+(0.03)0.12}_{-(0.07)0.21}$",
    r"$H_{0}$ = (42.10 ± 0.20) km $s^{-1}$ $Mpc^{-1}$",
    r"$A_{s}e^{-2\tau}$ = (1.1 ± 0.3) × $10^{-7}$",
    r"$\sum$ $q_{i}$ < 0.03 eV",
])
def test_markdown_to_index_retains_precise_number_not_the_year(qty, tmp_path):
    text = qty + " (90 %, condition X+Y (1999)). (22b)"
    source = f"<!-- kb_page: 5 -->\n\n{text}\n\nA distinct paragraph follows."
    md = postprocess_markdown(source)
    assert text in md
    assert estimate_tag(text) == "22b" and extract_equation_number(text) == 0
    blocks = build_source_blocks(md, doc_id="test")
    block, = [b for b in blocks if b["kind"] == "equation"]
    assert block["equation_tag"] == "22b" and block["page_start"] == 5
    entry, = _build_equation_index_payload(tmp_path/"test.md", blocks, md)["equations"]
    assert (entry["page_start"], entry["equation_number"], entry["equation_tag"]) == (5, 0, "22b")
    assert entry["equation_markdown"] == text and entry["anchor_id"] == block["anchor_id"]


@pytest.mark.parametrize("qty", [
    "x < 6 people", "From the sample x < 5", "q = (2 ± 3", "m = 1 ± -3", "p = 0.003",
    "No observation", "z = $3^{+0.4}_{+0.4}$", "A > 2 was reported", "x = 0.32 ± 0.21 (trial B)",
])
def test_confidence_in_text_is_not_a_display(qty):
    text = qty + " (95 %, two separate trials). (12)"
    assert not estimate_tag(text)
    assert not is_display_equation_block(text)


def test_source_round_trip_duplicate_tags_and_altered_labels():
    with fitz.open() as doc:
        page = doc.new_page(width=380, height=250)
        quote = "$t_{i}$ < 0.98 ms (95 %, trial 7)."
        for n, y in enumerate((44, 85), 7):
            page.insert_text((20, y), "t", fontsize=10)
            page.insert_text((23, y+2), "i", fontsize=7)
            page.insert_text((29, y), f"< 0.98 ms (95 %, trial 7). ({n})", fontsize=10)
        full = quote + " (7)"
        status, boxes = passage_geometry(page, full)
        assert status == "passage" and boxes and max(b["y"] + b["h"] for b in boxes) < .25
        assert passage_geometry(page, quote) == ("ambiguous", [])
        for a, b in [("0.98", "0.9"), ("<", ">"), ("95", "99"), ("_", "^"), ("trial 7", "trial 6"),
                     ("(7)", "(9)"), ("ms", "s"), ("$t_{i}$", "ti")]:
            assert passage_geometry(page, full.replace(a, b)) == ("none", [])


@pytest.mark.parametrize("rebuild", [False, True])
def test_exact_subnumbers_are_never_substituted_for_one_another(tmp_path, monkeypatch, rebuild):
    from kb import paper_guide_answer_post_runtime as guide
    from kb.converter.structured_indices import rebuild_structured_indices_for_markdown
    from kb.direct_question_evidence import direct_question_evidence_hits
    from kb.equation_images import PrintedEquation

    path = tmp_path/"paper.md"
    a = "$u_{e}$ < 0.71 ms (95 %, sample X), (18a)"
    b = "$u_{e}$ < 0.13 ms (95 %, sample Y). (18b)"
    c = "$u_{e}$ < 0.40 ms (95 %, sample Z). (18)"
    image = PrintedEquation(2, "A.18", "page_2_eq_1.png")
    path.write_text("\n\n".join(["<!-- kb_page: 2 -->", "# Results", a, b, c, image.markdown()]), encoding="utf-8")
    monkeypatch.setattr(guide, "_resolve_paper_guide_md_path", lambda *a, **kw: path)
    if rebuild:
        rebuild_structured_indices_for_markdown(path)
    for q, tag, expected in [
        ("What is the threshold in Eq. (18b)?", "18b", b),
        ("公式（18a）的条件是什么？", "18a", a),
        ("Explain equation (18).", "18", c),
        ("Explain Equation (A.18).", "A.18", image.locator()),
    ]:
        hit, = direct_question_evidence_hits(path, q)
        assert hit["text"] == expected and hit["meta"]["equation_tag"] == tag
        rec = guide._resolve_exact_equation_support_from_source("paper.pdf", prompt=q, db_dir=tmp_path)
        answer, proof = guide._build_exact_equation_support_answer(rec)
        assert f"Equation ({tag})" in answer and proof[0]["equation_tag"] == tag
        if tag == "A.18":
            assert rec["equation_evidence_status"] == "image_only" and not rec["equation_markdown"]
        else:
            assert rec["equation_markdown"] == expected
    assert not direct_question_evidence_hits(path, "Explain equation 18c.")
    for q in ["Compare equations (18a) and (18b).", "对照公式（18a）和（18b）"]:
        assert [h["text"] for h in direct_question_evidence_hits(path, q)] == [a, b]
        assert not guide._resolve_exact_equation_support_from_source("paper.pdf", prompt=q, db_dir=tmp_path)


@pytest.mark.parametrize("value", [
    "ζ(10, 42) < 0.31 (run A, flat ζ(10, 42), restricted);",
    "τ = $0.213^{+0.013}_{-0.008}$ (low power; flat τ prior; model B).",
    "$H_{0}$ = (62.1 ± 0.2) km $s^{-1}$ $Mpc^{-1}$, ($w_{0}$, $w_{a}$ varying),",
])
def test_explicit_model_conditions_without_a_confidence_percentage(value, tmp_path):
    text = value + " (14a)"
    assert estimate_tag(text) == "14a"
    md = postprocess_markdown("<!-- kb_page: 8 -->\n\n" + text)
    assert text in md
    blocks = build_source_blocks(md, doc_id="test")
    row, = _build_equation_index_payload(tmp_path/"test.md", blocks, md)["equations"]
    assert (row["page_start"], row["equation_number"], row["equation_tag"]) == (8, 0, "14a")
    assert row["equation_markdown"] == text


@pytest.mark.parametrize("text", [
    "x < 0.44 (see data on page 5). (1)", "The model gives x < 4 (low power, control). (4)",
    "x < 0.55 (low power, control", "2 < 3 (A, B). (4)", "x < 0.55 (95 %, test) (run I, model II). (3)",
    "x < 0.44 (low power, control) (1999). (12)", "x < 4 ((low power, A). (2)",
    "τ(1, 2) < 0.4 (trial A, model B). (3) (4)", "x < 0.44 (Smith, 1999). (4)",
])
def test_citation_numbers_or_comments_are_not_experimental_settings(text):
    assert not estimate_tag(text)


def test_separate_bounds_keep_argument_condition_and_subnumber_on_one_baseline():
    a = "q(2, 9) < 0.31 (run A, flat q(2, 9), model B);"
    b = "q(2, 9) < 0.27 (run A, flat prior, model C)."
    lines = [_line(_span(x, y, w, s)) for y, value, mark in ((71, a, "(44a)"), (85, b, "(44b)"))
             for x, w, s in ((10, 205, value), (236, 22, mark))]
    reader = PrintedEstimates(SimpleNamespace())
    assert [r.text for r in reader.rows(lines)] == [a+" (44a)", b+" (44b)"]
    for k, v in (("text", "(44c)"), ("origin", (236, 89))):
        changed = deepcopy(lines)
        changed[-1]["spans"][0][k] = v
        assert not reader.rows(changed)


def _insert_threshold(page, y: int, note: str = "", tag: int = 7):
    page.insert_text((20, y-32), "Our measurements give the following bound:", fontsize=10)
    if note:
        page.insert_text((20, y-16), note, fontsize=10)
    page.insert_text((20, y), "t", fontsize=10)
    page.insert_text((23, y+2), "i", fontsize=7)
    page.insert_text((29, y), f"< 0.98 ms (95 %, trial 7). ({tag})", fontsize=10)
    page.insert_text((20, y+30), "The estimate is stable across trials.", fontsize=10)


def test_complete_measurement_with_contiguous_prose_and_an_optional_final_tag():
    lead = "Our measurements give the following bound:\n"
    row = "$t_{i}$ < 0.98 ms (95 %, trial 7)."
    suffix = " (7)\nThe estimate is stable across trials."
    with fitz.open() as doc:
        page = doc.new_page(width=380, height=290)
        _insert_threshold(page, 70)
        for text, lines in [(lead + row, 2), (lead + row + suffix, 3), (row + suffix, 2)]:
            status, boxes = passage_geometry(page, text)
            assert status == "passage" and len(boxes) >= lines
        for a, b in [("0.98", "0.9"), ("<", ">"), ("95", "99"), ("_", "^"), ("trial 7", "trial 6"),
                     (" (7)", ""), ("(7)", "(8)"), ("ms", "s"), ("$t_{i}$", "ti"), ("stable", "unstable"),
                     ("measurements", "guesses")]:
            assert passage_geometry(page, (lead + row + suffix).replace(a, b)) == ("none", [])
        _insert_threshold(page, 186, tag=8)
        assert passage_geometry(page, lead + row) == ("ambiguous", [])
        assert passage_geometry(page, lead + row + suffix)[0] == "passage"
        different = doc.new_page(width=380, height=290)
        _insert_threshold(different, 70, "Only after excluding the initial trial.")
        assert passage_geometry(different, lead + row) == ("none", [])
