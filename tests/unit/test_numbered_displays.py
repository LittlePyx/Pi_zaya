from __future__ import annotations

from copy import deepcopy

import fitz
import pytest

from kb.converter.models import TextBlock
from kb.converter.numbered_displays import separate_displays
from kb.converter.pdf_formula_regions import formula_regions


def _line(text, x, y, width, font="CMR10", size=10):
    box = (x, y - size * .8, x + width, y + size * .2)
    return dict(dir=(1, 0), bbox=box,
                spans=[dict(text=text, font=font, size=size, bbox=box, origin=(x, y))])


def _sample(doc, monkeypatch, fault=""):
    page = doc.new_page(width=480, height=300)
    rows = [_line("x =", 70, 105, 18, "CMMI10"), _line("Y", 98, 105, 16, "CMEX10"),
            _line("\x00", 130, 105, 5, "CMEX10"), _line("a", 140, 105, 6, "CMMI10"),
            _line("\x01", 150, 105, 6, "CMEX10"), _line("(23)", 386, 105, 18, "Times"),
            _line("i", 105, 119, 3, "CMMI7", 7)]
    printed = ["x =", "P", "(", "a", ")", "(23)", "i"]
    if fault == "rotated":
        rows[1]["dir"] = (0, -1)
    if fault == "prose":
        rows.append(_line("a body line", 162, 105, 72, "Times"))
        printed.append("a body line")
    if fault == "two_tags":
        rows.append(_line("(25)", 200, 105, 18, "Times"))
        printed.append("(25)")
    if fault == "year":
        rows[5]["spans"][0]["text"] = printed[5] = "(2016)"
    if fault == "duplicate":
        rows.append(_line("(23)", 386, 220, 18, "Times"))
        printed.append("(23)")
    if fault == "normal":
        for row in rows:
            row["spans"][0]["font"] = "Times"
    blocks = []
    for i, (r, t) in enumerate(zip(rows, printed)):
        s = r["spans"][0]
        if i != 5 or fault != "unpainted":
            page.insert_text(s["origin"], t, fontsize=s["size"])
        blocks.append(TextBlock(text=s["text"], bbox=r["bbox"], is_math=i < 5,
                                is_table=i == 6 and fault == "table",
                                verified_estimate=i == 1 and fault == "estimate"))
    if fault == "masked":
        blocks.append(TextBlock(text="![Figure 1](./figure.png)", bbox=(60, 23, 234, 108)))
    if fault == "different":
        blocks[5].text = "(24)"
    monkeypatch.setattr("kb.converter.pdf_formula_regions.get_pdf_text",
                        lambda *a, **kw: {"blocks": [{"lines": rows}]})
    return page, blocks


def test_product_index_below_a_visible_gap_is_not_severed(monkeypatch):
    with fitz.open() as doc:
        page, blocks = _sample(doc, monkeypatch)
        crop = formula_regions(page, blocks)[0]
        assert crop.label == "23" and crop.members == tuple(range(7))
        assert crop.clip[3] > 119


@pytest.mark.parametrize("fault", [
    "rotated", "prose", "two_tags", "year", "duplicate", "normal", "unpainted",
    "table", "estimate", "masked", "different",
])
def test_unproven_number_or_foreign_content_preserves_the_source(monkeypatch, fault):
    with fitz.open() as doc:
        page, blocks = _sample(doc, monkeypatch, fault)
        assert not formula_regions(page, blocks)


def test_split_at_label_retains_first_word_of_next_row_and_protects_estimates():
    rows = [_line("x = y", 80, 50, 30, "CMMI10"), _line("(11)", 386, 50, 18),
            _line("each", 64, 64, 20), _line("z = a", 87, 64, 32, "CMMI10"),
            _line("(12)", 386, 64, 18)]
    raw = [dict(lines=rows, bbox=(64, 42, 404, 66), type=0)]
    original = deepcopy(raw)
    left, right = separate_displays(raw, lambda l: False)
    assert left["lines"] == rows[:2] and right["lines"] == rows[2:]
    assert left["bbox"] == (80, 42, 404, 52)
    assert raw == original
    assert separate_displays(raw, lambda l: l == rows[2]) == original
    rows[1]["spans"][0]["text"] = "(4a)"
    rows[4]["spans"][0]["text"] = "(4b)"
    assert separate_displays(raw, lambda l: False) == raw


def test_explanation_bound_to_a_tex_underbrace_is_inseparable():
    from kb.converter.numbered_displays import _underbraces

    brace = _line("|    {z     }", 160, 125, 64, "txexs")
    note = _line("spatial location", 168, 136, 48, "Roman", 7)
    next_line = _line("A paragraph follows", 93, 151, 213, "Roman")
    assert _underbraces([brace, note, next_line], 100, 10) == [note]
    for bad in [[], [_line("spatial location", 228, 136, 48, "Roman", 7)], [note, deepcopy(note)]]:
        assert _underbraces([brace, *bad, next_line], 100, 10) is None


def test_fraction_requires_a_rule_between_its_own_operands():
    from kb.converter.numbered_displays import _drawn_fraction

    with fitz.open() as doc:
        page = doc.new_page()
        operands = [_line("=", 120, 100, 9), _line("n", 133, 94, 6), _line("m", 133, 106, 6)]
        runs = [row["spans"][0] for row in operands]
        assert not _drawn_fraction(page.get_drawings, runs, 10)
        page.draw_line((150, 98), (164, 98), width=.65)
        assert not _drawn_fraction(page.get_drawings, runs, 10)
        page.draw_line((132, 98), (140, 98), width=.65)
        assert _drawn_fraction(page.get_drawings, runs, 10)
        assert not _drawn_fraction(page.get_drawings, runs[:-1], 10)


def test_operand_following_a_colon_leaves_the_entire_previous_sentence():
    first = _line("First update every edge:", 35, 50, 100, "Roman")
    variable = _line("a", 173, 62, 7, "CMMI10")
    index = _line("jk", 178, 66, 6, "CMMI7", 7)
    index["spans"].append(_line("i", 184, 66, 3, "CMMI7", 7)["spans"][0])
    raw = [dict(lines=[first, variable, index]), dict(lines=[_line("(13)", 386, 62, 18)])]
    kept, body, number = separate_displays(raw, lambda l: False)
    assert kept["lines"] == [first] and body["lines"] == [variable, index] and number is raw[1]
    assert separate_displays(raw[:1], lambda l: False) == raw[:1]
    assert separate_displays(raw, lambda l: l is variable) == raw


def test_following_figure_mention_does_not_relabel_an_equation_as_its_figure():
    from kb.converter.page_image_markdown import cleanup_page_local_image_markdown
    from kb.equation_images import PrintedEquation

    image = PrintedEquation(7, "12", "page_7_eq_2.png").markdown()
    figure = "![Image: long generated alternative](./assets/page_7_fig_1.png)"
    body = "\n\n".join([image, "Figure 15 shows the estimates.", figure, "Figure 3. Actual plot."])
    assert cleanup_page_local_image_markdown(body, page_index=6) == body.replace(
        "Image: long generated alternative", "Figure 3"
    )


def test_link_repair_never_swaps_a_figure_and_a_missing_equation(tmp_path):
    from kb.converter.page_image_markdown import repair_broken_image_links
    from kb.equation_images import PrintedEquation

    assets = tmp_path / "assets"
    assets.mkdir()
    plot = assets / "page_4_fig_1.png"
    plot.touch()
    equation = PrintedEquation(4, "12", "page_4_eq_2.png").markdown()
    assert repair_broken_image_links(equation, save_dir=tmp_path, assets_dir=assets) == equation
    (assets / "page_4_eq_2.png").touch()
    figure = "![Figure 1](./assets/page_4_fig_1.png)"
    another = "![Figure 2](./assets/figure_2.png)"
    text = "\n\n".join([figure, another])
    assert repair_broken_image_links(text, save_dir=tmp_path, assets_dir=assets) == text
