from __future__ import annotations

import copy

import fitz
import pytest

from kb.converter.column_figures import column_break, keep_column_sentence
from kb.pdf_passage_geometry import passage_geometry


def _fixture(doc):
    page = doc.new_page(width=600, height=800)
    intro = "We compared two independent measurements."
    tail = "We corrected the measured observation with"
    head = "the dark field recorded before each trial."
    caption = "Fig. 8. A calibration plot.\nThe control data are shown here.\nBars denote the standard deviation."
    result = "The settings were unchanged."

    def put(x, y, value):
        page.insert_text((x, y), value, fontname="cour", fontsize=10, lineheight=1.1)

    put(38, 692, "Calibration was repeated.\n" + intro + "\n" + tail)
    for x, y, value in [(459, 100, "1"), (512, 100, "2"), (320, 100, "3"),
                        (320, 200, "4"), (521, 211, "5")]:
        put(x, y, value)
    put(310, 250, caption)
    put(310, 301, head + "\n" + result)
    panel = "![Figure 8](./assets/page_4_fig_1.png)\n\n*" + caption.replace("\n", " ") + "*"
    text = "\n\n".join((intro + " " + tail, panel, head + " " + result))
    quote = tail + " " + head
    return page, text, "\n\n".join((intro, panel, quote + " " + result)), quote


def test_only_matching_panel_moves_and_highlighting_covers_both_body_lines():
    with fitz.open() as doc:
        page, text, fixed, quote = _fixture(doc)
        assert keep_column_sentence(text, page, 4) == fixed
        assert keep_column_sentence(text + "\n", page, 4) == fixed + "\n"
        assert keep_column_sentence(fixed, page, 4) == fixed
        kind, boxes = passage_geometry(page, quote)
        assert kind == "passage" and len(boxes) == 2
        assert boxes[0]["x"] < .1 and boxes[0]["y"] > .8
        assert boxes[1]["x"] > .5 and boxes[1]["y"] > .35
        assert passage_geometry(page, quote.replace("the dark ", "")) == ("none", [])
        assert passage_geometry(page, "The control data are shown here.")[0] == "passage"
        assert keep_column_sentence(text, page, 5) == text
        for bad in ("Fig. 1.", "Fig. 18.", "Table 8."):
            other = text.replace("Fig. 8.", bad)
            assert keep_column_sentence(other, page, 4) == other
        for word in ("observation", "dark"):
            other = text.replace(word, "characteristic")
            assert keep_column_sentence(other, page, 4) == other


@pytest.mark.parametrize("defect", ["qualifier", "caption", "indent", "axis", "column", "duplicate"])
def test_a_missing_caption_or_an_intervening_qualification_disallows_the_join(monkeypatch, defect):
    with fitz.open() as doc:
        page, text, _, quote = _fixture(doc)
        raw = page.get_text("rawdict")
        blocks = raw["blocks"]
        gap = column_break(blocks, 600, 800)
        assert gap
        if defect == "qualifier":
            chars = blocks[1]["lines"][0]["spans"][0]["chars"]
            chars[:] = [{**chars[0], "c": c} for c in "But not always"]
        elif defect == "caption":
            blocks.pop(gap.right-1)
        elif defect == "indent":
            blocks[gap.right]["lines"][0]["bbox"] = (360, 291, 560, 304)
        elif defect == "axis":
            blocks.pop(2)
        elif defect == "column":
            blocks[2]["bbox"] = (10, 120, 25, 131)
        else:
            blocks += copy.deepcopy(blocks)
        assert column_break(blocks, 600, 800) is None
        monkeypatch.setattr(page, "get_text", lambda *a, **kw: raw)
        assert passage_geometry(page, quote) == ("none", [])
        assert keep_column_sentence(text, page, 4) == text
