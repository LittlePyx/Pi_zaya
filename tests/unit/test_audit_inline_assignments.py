from __future__ import annotations

import json

import pytest

from tools.research_qa.audit_inline_assignments import _printed, check_page


_TEXT = "The report specifies a value of km,j = 16 for the smaller set in this study."
_RAISED = "The remaining group consists of 12d additional parameters for each layer."
_METHOD = "The original trial found an improvement."


def _pair():
    before = _METHOD + "\n$$\n" + _TEXT + "\n$$\n" + _RAISED
    after = " ".join((_METHOD, _TEXT.replace("km,j", "$k_{m,j}$"), _RAISED.replace("12d", "$12^{d}$")))
    ink = _printed(_METHOD + _TEXT + _RAISED)
    positions = [(80, 10)] * len(ink)
    start = ink.index("km,j") + 1
    positions[start:start + 3] = [(82, 7)] * 3
    positions[ink.index("12d") + 2] = (77, 7)
    return before, after, ink, positions


def test_require_complete_prose_and_correct_typography_without_exporting_any_passage():
    before, after, ink, positions = _pair()
    extra = "\n$$\nx = 4\n$$"
    result = check_page(before + extra, after + extra, ink, positions, 8)
    assert result["page"] == 8 and result["raised"] == result["lowered"] == 1
    assert result["script_glyphs"] == 4
    assert result["retained_displays"] == result["unwrapped_displays"] == 1
    assert "report" not in json.dumps(result)


@pytest.mark.parametrize("replacement", ["kmj", "kM,j", "kn,j", "km,J", "k m; j"])
def test_script_needs_exact_unique_printed_context(replacement):
    before, after, ink, positions = _pair()
    with pytest.raises(ValueError, match="unique"):
        check_page(before, after, ink.replace("km,j", replacement), positions, 1)


def test_reject_duplicate_context_wrong_baseline_or_full_size():
    before, after, ink, positions = _pair()
    with pytest.raises(ValueError, match="unique"):
        check_page(before, after, ink + ink, positions * 2, 1)
    for token, index, shift in [("km,j", 2, (78, 6)), ("12d", 2, (77, 10)), ("12d", 1, (76, 9))]:
        bad = positions.copy()
        bad[ink.index(token) + index] = shift
        with pytest.raises(ValueError, match="base"):
            check_page(before, after, ink, bad, 1)


def test_reject_missing_display_unrelated_prose_and_changes_outside_the_assignment():
    before, after, ink, positions = _pair()
    with pytest.raises(ValueError, match="Removed display"):
        check_page(before + "\n$$\nx = 3\n$$", after + " x = 3", ink, positions, 1)
    with pytest.raises(ValueError, match="Removed display"):
        check_page(before, after, ink.replace("report", "result"), positions, 1)
    with pytest.raises(ValueError, match="Unexpected"):
        check_page(before, after.replace("original", "revised"), ink, positions, 1)
    with pytest.raises(ValueError, match="Unexpected"):
        check_page(before, after + "\n$$\n1\n$$", ink, positions, 1)
