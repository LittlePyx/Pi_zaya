from __future__ import annotations

from types import SimpleNamespace

import pytest

from kb.converter.pdf_heading_evidence import heading_repairs


def _line(text, x, y, *, size=10, face="Regular"):
    return {"bbox": (x, y - size, x + 90, y + 1),
            "spans": [{"text": text, "size": size, "font": face, "origin": (x, y)}]}


class _Source(list):
    def __init__(self, *blocks, bookmark=""):
        rows = [{"lines": lines} for lines in blocks]
        super().__init__([SimpleNamespace(rect=SimpleNamespace(height=780),
                                         get_text=lambda *a, **kw: {"blocks": rows})])
        self.bookmark = bookmark

    def get_toc(self):
        return [[1, self.bookmark, 1]] if self.bookmark else []


_MARK = "<!-- kb_page: 1 -->\n"
_BANNER = "Optics Journal © Research Society 2023"
_TITLE = "# A comparison of camera sensors"
_CODE = "A n n o t a t e the selected sample."
_ITEM = "1. Divide the measured values by the following coefficient:"
_YEAR = "1999 ). The experiment was performed indoors"
_EQUATION = "3 (6) where the final transformation is defined by x = g (7)"


def _check(text, source, expected):
    plan = heading_repairs(text, source)
    assert plan.diagnostics() == ({expected: 1} if expected else {})
    result = plan.apply(text)
    assert result == (text.replace("## ", "", 1) if expected else text)
    assert heading_repairs(result, source).apply(result) == result


def _banner(*, height=45, size=15):
    return [[_line("Optics Journal", 10, height), _line("© Research Society 2023", 360, height)],
            [_line(_TITLE[2:], 100, 92, size=size, face="Bold")]]


def _code(*, intro="def sample(x):", indent=24):
    return [[_line(intro, 12, 90), _line("# A n n o t a t e", 24, 101), _line("the selected sample.", 100, 101),
             _line("# More information", indent, 112)]]


def _steps(*, prefix="Take these steps:", last="3. Save results", face="Regular", indent=45):
    return [[_line(prefix, 22, 204)], [_line(_ITEM, 45, 222, face=face)],
            [_line("2. Repeat", 45, 264)], [_line(last, indent, 276)]]


def _paragraph(*, x=20, lead="according to earlier results (D. Smith", follow="formed indoors"):
    return [[_line(lead, 20, 330), _line("1999). The experiment was per-", x, 342),
             _line(follow, 20, 354)]]


def _formula(*, subscript=7, offset=1, label="(7)"):
    return [[_line("p = f", 150, 111), _line("3", 205, 114, size=subscript), _line("(6)", 390, 111)],
            [_line("where the final transformation is defined by", 80, 128)],
            [_line("x = g", 150, 149), _line(label, 390 + offset, 149)]]


@pytest.mark.parametrize("title,body,reason,blocks", [
    (_BANNER, _TITLE, "masthead", _banner()), (_ITEM, "", "list_step", _steps()),
    (_CODE, "", "code_comment", _code()), (_YEAR, "", "continuation", _paragraph()),
    (_EQUATION, "", "equation_tail", _formula()),
])
def test_remove_only_the_heading_prefix_on_an_unambiguous_page(title, body, reason, blocks):
    content = "## " + title + "\n\n" + body
    _check(_MARK + content, _Source(*blocks), reason)
    _check(_MARK + content, _Source(*blocks, bookmark=title), None)
    _check(_MARK + content, _Source(*blocks, *blocks), None)
    _check(_MARK + "~~~\n" + content + "\n~~~", _Source(*blocks), None)
    _check(_MARK + content.replace("## ", "# ", 1), _Source(*blocks), None)


@pytest.mark.parametrize("title,blocks", [
    (_BANNER, _banner(height=88)), (_BANNER, _banner(size=11)),
    (_ITEM, _steps(face="Bold")), (_ITEM, _steps(prefix="Introduction.")),
    (_ITEM, _steps(last="4. Different section")), (_ITEM, _steps(indent=120)),
    (_CODE, _code(intro="Next section:")), (_CODE, _code(indent=40)),
    (_YEAR, _paragraph(x=200)), (_YEAR, _paragraph(lead="Published in 1984.")),
    (_YEAR, _paragraph(follow="formed outdoors")), (_EQUATION, _formula(offset=-35)),
    (_EQUATION, _formula(subscript=10)), (_EQUATION, _formula(label="(9)")),
])
def test_weak_or_contradictory_signals_cannot_demote_a_title(title, blocks):
    _check(_MARK + "## " + title + "\n\n" + _TITLE, _Source(*blocks), None)


def test_publisher_needs_the_following_title_and_must_be_first_on_the_page():
    _check(_MARK + "## " + _BANNER + "\n# A different article", _Source(*_banner()), None)
    _check(_MARK + "Lead\n## " + _BANNER + "\n" + _TITLE, _Source(*_banner()), None)
