from __future__ import annotations

from types import SimpleNamespace

import fitz
import pytest

from kb.converter.pdf_figure_captions import finalize_pdf_prose
from kb.converter.pdf_heading_evidence import heading_diagnostics, heading_repairs, repair_pdf_headings
from kb.converter.prose_fidelity import repair_prose_fidelity
from kb.converter.quality_repair import repair_markdown_text


def _demotions(text, doc):
    return heading_repairs(text, doc).demotions


def _line(text, size=10, *, note="", top=110):
    spans = [{"text": text, "size": size, "origin": (20, top)}]
    if note:
        spans.insert(0, {"text": note, "size": size * .7, "origin": (15, top - size * .35)})
    return {"spans": spans, "bbox": (12, top, 220, top + 10)}


class _Document(list):
    def __init__(self, lines=(), *, outline=(), links=(), pages=()):
        self.outline = outline
        super().__init__([SimpleNamespace(
            get_text=lambda *a, **kw: {"blocks": [{"lines": lines}]},
            rect=SimpleNamespace(height=800), get_links=lambda: links, parent=self,
        )])
        for body in pages:
            self.append(SimpleNamespace(get_text=lambda *a, value=body, **kw: value))

    def get_toc(self):
        return self.outline


_MARK = "<!-- kb_page: 1 -->\n"
_GRAPH = "**Figure 5.** Sample intervals\n## 4 days\n## 8 days\n"
_SAMPLES = [_line("Figure 5 | Sample intervals")] + [_line(str(i), 6) for i in range(4)]


def test_real_source_toc_repair_preserves_local_chapter_and_exact_text(tmp_path):
    path = tmp_path / "paper.pdf"
    text = (_MARK + "## Contents\n## 1 Introduction 1\n2 Methods . . . . 2\n"
            "## 2.1 Setup . . . . 2\n## 2.2 Results . . . . 2\n## 3 Closing . . . . 3\n"
            "## 1. Introduction\n\n<!-- kb_page: 2 -->\n## 2.1. Setup\n")
    with fitz.open() as doc:
        for _ in range(3):
            doc.new_page()
        doc.set_toc([[1, "1 Introduction", 1], [1, "2 Methods", 2], [2, "Setup", 2],
                     [2, "2.2 Results", 2], [1, "Closing", 3]])
        for i in range(3):
            doc[0].insert_link({"kind": fitz.LINK_GOTO, "page": i, "to": fitz.Point(10, 50),
                                "from": fitz.Rect(10, 20 + i * 15, 40, 30 + i * 15)})
        doc.save(path)
    assert heading_diagnostics(text, path) == {"contents": 4}
    assert not heading_diagnostics(text, tmp_path / "absent.pdf")
    with fitz.open(path) as doc:
        repaired = finalize_pdf_prose(text, doc)
        assert finalize_pdf_prose(repaired, doc) == repaired
    assert repaired == "\n".join(s.removeprefix("## ") if i in {2, 4, 5, 6} else s
                                for i, s in enumerate(text.split("\n")))
    assert repair_prose_fidelity(text, source_pdf=path)[0] == repaired
    assert repair_prose_fidelity(text)[0] == text
    result = repair_markdown_text(tmp_path / "out.md", text, source_pdf_path=path, issue_codes=["prose_fidelity"])
    assert result["source_quality_before"]["source_heading_repairs"] == {"contents": 4}
    assert result["repaired_text"] == repaired
    assert not result["source_quality_after"]["source_heading_repairs"]


@pytest.mark.parametrize("section,name,source,expected", [
    ("subsection.3.1", "3.1 Detail", "3.1. Detail", True),
    ("subsection.3.2", "3.1 Detail", "3.1. Detail", False),
    ("subsection.3.1", "3.1 Detail", "3.1. Detailed", False),
    ("subsection.3.1", "3.1 Detail", "3.2. Detail", False),
])
def test_named_link_before_page_break_needs_printed_number_and_text(section, name, source, expected):
    text = _MARK + "".join(f"## {s} . . . . 2\n" for s in ("1 Intro", "2 Methods", "3 Results"))
    text += f"## {name} . . . . 3\n"
    doc = _Document(outline=[[1, s, 2] for s in ("Intro", "Methods", "Results", "Detail")],
                    links=[{"page": 1, "nameddest": section}], pages=["", source])
    assert (4 in _demotions(text, doc)) is expected
    assert not _demotions(text, _Document(outline=doc.outline, pages=["", source]))


def test_axis_evidence_needs_repeated_printed_labels_small_type_ticks_and_matching_caption():
    source = _MARK + _GRAPH + "## 12 days\n## 13 days\n## Methods\n"
    lines = _SAMPLES + [_line("4 days", 7), _line("8 days", 7), _line("12 days", 10), _line("13 days", 6)]
    doc = _Document(lines, outline=[[1, "13 days", 1]])
    assert _demotions(source, doc) == {2: "chart", 3: "chart"}
    assert not _demotions(source.replace("Figure 5", "Figure 6"), doc)
    assert not _demotions(source, _Document(lines[:4] + lines[5:]))
    assert not _demotions(source, _Document(lines[:6]))
    assert "## 4 days" in repair_pdf_headings(source, _Document(lines + [_line("4 days")]))


def test_split_plot_legend_and_footnote_are_not_sections():
    doc = _Document(_SAMPLES + [_line(s, 6) for s in ("5", "A: 4", "B: 3", "8", "A: 6", "B: 7")]
                    + [_line("See also", 9, note="7", top=702), _line("the appendix.")])
    text = _MARK + "**Figure 5.** Test\n## 5 A: 4 B: 3\n## 8 A: 6 B: 7\n## 7 See also the appendix.\n"
    assert _demotions(text, doc) == {2: "chart", 3: "chart", 4: "footnote"}
    text = text.replace("\n", "\r\n")
    assert repair_pdf_headings(text, doc) == text.replace("## ", "")


@pytest.mark.parametrize("number,top,body", [("3", 701, "See also Section 2"), ("1", 132, "See also Section 2"),
                                              ("1", 701, "See also Section 22")])
def test_other_footnotes_and_numbers_in_body_stay_headings(number, top, body):
    doc = _Document([_line(body, note=number, top=top)])
    source = _MARK + "## 1 See also Section 2\n"
    assert repair_pdf_headings(source, doc) == source


def test_equation_needs_separate_source_fragments_adjacent_to_math():
    text = _MARK + "$$\na^{5}\n$$\n## 5 is the radius of the sphere\n$$\nb\n$$\n"
    text += "## 1 T obs\n$$\n\\sum_i a_i\n$$\n## 2 Results\n"
    lines = [_line("5", 6), _line("is the radius of the sphere"), _line("1"), _line("Tobs"), _line("∑")]
    assert _demotions(text, _Document(lines)) == {4: "equation", 8: "equation"}
    assert not _demotions(text, _Document(lines + [_line("5 is the radius of the sphere"), _line("1 T obs")]))
    assert not _demotions(text.replace("$$", ""), _Document(lines))


@pytest.mark.parametrize("wrapper", [
    "~~~md\n{}\n~~~", "$$\n{}\n$$", "\\[\n{}\n\\]", "<!-- kb_page: 1 -->\n{}",
    "~~~\n{}\n", "<!-- kb_page: 0 -->\n{}", "<!-- kb_page: 3 -->\n{}",
])
def test_ambiguous_pages_code_math_and_nonheadings_untouched(wrapper):
    doc = _Document(_SAMPLES + [_line("4 days", 7), _line("8 days", 7)])
    text = _MARK + wrapper.format(_GRAPH) + "\n# 4 days\n| ## 8 days |\n"
    assert repair_pdf_headings(text, doc) == text
    assert not _demotions(_GRAPH, doc)
    assert not _demotions(text, None)


def _title_source(*, following="The authors compare three different approaches", outline=None, extra=None):
    return _Document([
        _line("A.3.2", 11, top=90), _line("MODEL SIZE", 11, top=90) | {"bbox": (48, 90, 240, 102)},
        _line(following, top=113), *(extra or []),
    ], outline=outline if outline is not None else [[3, "A.3.2 Model size", 1]])


def test_existing_subsection_and_joined_first_sentence_require_real_printed_boundaries():
    doc = _title_source()
    original = _MARK + "## A.3.1 Data\n\nA.3.2 M ODEL S IZE The authors compare three different approaches in Table 1."
    expected = _MARK + "## A.3.1 Data\n\n## A.3.2 MODEL SIZE\n\nThe authors compare three different approaches in Table 1."
    assert heading_repairs(original, doc).diagnostics() == {"split_title": 1}
    assert repair_pdf_headings(original, doc) == expected
    assert repair_pdf_headings(expected, doc) == expected
    for newline in ("\n", "\r\n"):
        source = (_MARK + "\nA.3.2 MODEL SIZE\n").replace("\n", newline)
        assert repair_pdf_headings(source, doc) == source.replace("A.3.2", "#### A.3.2")
        assert heading_repairs(source, doc).diagnostics() == {"bare_title": 1}


@pytest.mark.parametrize("doc", [
    _title_source(following="The authors did not compare three different approaches"),
    _title_source(outline=[]),
    _title_source(outline=[[3, "A.3.1 Model size", 1]]),
    _title_source(outline=[[3, "Model size", 2]]),
    _title_source(outline=[[3, "Model sizes", 1]]),
    _title_source(extra=[_line("A.3.2 MODEL SIZE", top=300)]),
])
def test_title_alone_cannot_authorize_a_split(doc):
    text = _MARK + "\nA.3.2 MODEL SIZE The authors compare three different approaches in Table 1.\n"
    assert repair_pdf_headings(text, doc) == text


@pytest.mark.parametrize("body", [
    "A.3.2 MODEL SIZE . . . . 8", "A.3.2 MODEL SIZE\n\nA.3.2 MODEL SIZE",
    "~~~\n\nA.3.2 MODEL SIZE\n\n~~~", "$$\n\nA.3.2 MODEL SIZE\n\n$$",
    "<!-- kb_source_recovery: 1 -->\n\nA.3.2 MODEL SIZE",
    "## A.3.1 Data\n\n### A.3.3 Results\n\nA.3.2 MODEL SIZE",
    "text on a previous line\nA.3.2 MODEL SIZE", "A.3.2 MODEL SIZE\nwrapped continuation",
    "A.3.2 Model Size", "A.3.2 MODEL SIZE | 0.530 |", "A.3.2 MODEL SIZE ## Title",
])
def test_ambiguous_or_protected_subsection_remains_unchanged(body):
    source = _MARK + "\n" + body + "\n"
    assert repair_pdf_headings(source, _title_source()) == source
