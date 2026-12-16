from __future__ import annotations

from dataclasses import replace

import pytest

from tools.research_qa.audit_reference_ink import Line, _accent, _across, _proof


def test_only_superimposed_accents_are_composed():
    mark = {"c": "´", "bbox": [10.1, 14.2, 13.9, 22.2]}
    base = {"c": "ı", "bbox": [10, 14, 14, 22]}
    assert _accent(mark, base) == "í"
    assert _accent(dict(mark, c="¨"), base) == "ï"
    assert _accent(dict(mark, c="ˇ"), dict(base, c="z")) == "ž"
    assert not _accent(dict(mark, bbox=[14, 14, 18, 22]), base)
    assert not _accent(dict(mark, bbox=[10, 9, 14, 17]), base)
    assert not _accent(mark, dict(base, c="1"))


def _line(text, y, page=1):
    return Line(page, (20, y, 200, y + 8), text)


def test_preserve_accents_case_punctuation_and_unbroken_word_boundaries():
    lines = [_line("García,J.,Countingmeasure-", 50), _line("mentsincoldwater.", 59), _line("2019,86.", 68)]
    expected = "García, J., Counting measurements in cold water. 2019, 86."
    assert _proof(expected, lines, 1, 1)["line_hyphens"] == 1
    assert _proof(expected.replace("ments", "-ments"), lines, 1, 1)["line_hyphens"] == 0
    for a, b in [("í", "i"), ("G", "g"), ("J.", "J"), ("86", "68"), ("cold", "")]:
        assert _proof(expected.replace(a, b), lines, 1, 1) is None
    assert _proof(expected, lines * 2, 1, 1) is None
    assert _proof(expected, [lines[0], _line(lines[1].text, 97), lines[2]], 1, 1) is None
    assert _proof(expected, [replace(lines[0], box=(20, 50, 143, 58)), *lines[1:]], 1, 1) is None
    assert _proof(expected[:expected.index("ments")], lines, 1, 1) is None


@pytest.mark.parametrize("incorrect", ["footer", "margin", "title", "page", "middle"])
def test_a_physical_break_only_excludes_the_repeated_running_head_and_own_folio(incorrect):
    first = [_line("MeasurementReview", 20), _line("Park.Observationsatsea.", 887), _line("1", 940)]
    second = [_line("MeasurementReview", 20, 2), _line("2018,22.", 106, 2), _line("B.,Anotherresult.", 117, 2)]
    text = "Park. Observations at sea. 2018, 22."

    def verify():
        return _proof(text, _across(first, second, (1000, 1000)), 1, 2)

    assert verify()["pages"] == [1, 2]
    if incorrect == "footer":
        first[-1] = _line("2", 940)
    elif incorrect == "margin":
        first[-1] = _line("1", 900)
    elif incorrect == "title":
        second[0] = _line("DifferentReview", 20, 2)
    elif incorrect == "page":
        second[:] = [replace(row, page=3) for row in second]
    else:
        first.insert(-1, _line("Missinginterior.", 898))
    assert verify() is None
