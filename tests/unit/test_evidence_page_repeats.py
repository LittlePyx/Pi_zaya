from __future__ import annotations

from copy import deepcopy

import pytest

from kb.agent.tools import _extract_readable_evidence_sentence, _fallback_grounded_answer
from kb.multi_evidence_retrieval import complementary_excerpts

_QUERY = "How do the amplitude constraints compare between the peak and baseline measurements?"
_FIRST = ("At fixed temperature the amplitude constraint in Eq. (4a) was −25 mV at the peak, "
          "compared with the baseline high-ℓmeasurement taken in March.")
_SPACED = _FIRST.replace("(4a)", "( 4a )").replace("-ℓmeasurement", "- ℓ measurement")
_ALT = ("The baseline amplitude was determined from an independent sample, with the peak "
        "measurement taken in the second scan.")


def _hit(sentence, p=3, **fields):
    return {"text": "Observations. " + sentence, "meta": {
        "source_path": "sample.md", "local_evidence_excerpt": sentence, "page_start": p, "page_end": p, **fields,
    }}


def _rows(third=_SPACED):
    return [
        _hit(_FIRST), _hit("The baseline depends on temperature and pressure in the apparatus."),
        _hit(third), _hit("The experimental peak marks the end of heating.", 4),
        _hit(_ALT, 5), _hit("Other observations were made on site.", 6),
    ]


def _choose(rows, query=_QUERY):
    selected = list(enumerate(rows[:4], 1))
    result = complementary_excerpts(query, rows, selected, render_preview=_extract_readable_evidence_sentence)
    assert [n for n, _ in selected] == [1, 2, 3, 4]
    assert all(hit is rows[n - 1] for n, hit in result)
    return [n for n, _ in result]


@pytest.mark.parametrize("third", [_FIRST, _SPACED])
def test_repeat_on_the_same_physical_page_frees_one_slot_without_changing_the_candidates(third):
    rows = _rows(third)
    original = deepcopy(rows)
    assert _choose(rows) == [1, 2, 5, 4]
    answer = _fallback_grounded_answer(_QUERY, rows)
    assert "[5]." in answer and "[3]." not in answer and "[4]." in answer
    assert "independent sample" in answer and "−25 mV" in answer
    assert rows == original


@pytest.mark.parametrize("before,after", [
    ("−25", "+25"), ("25", "2 5"), ("25", "2.5"), ("mV", "MV"), ("was", "was not"),
    ("peak", "minimum"), ("( 4a )", "( 4b )"), ("ℓ", "l"), ("fixed", "variable"),
    ("temperature", "tem perature"), ("the peak", "thepeak"),
])
def test_a_different_number_unit_sign_condition_or_word_boundary_is_not_a_duplicate(before, after):
    assert before in _SPACED
    assert _choose(_rows(_SPACED.replace(before, after))) == [1, 2, 3, 4]


@pytest.mark.parametrize("field", [
    {"page_end": 4}, {"page_start": 4, "page_end": 4}, {"source_path": "other.md"}, {"page_start": None},
    {"local_phrase_match": True}, {"local_companion_of": 2}, {"structured_kind": "table_row"},
    {"local_excerpt_joined": True}, {"evidence_ready": False}, {"citation_plan_evidence_quote": _FIRST},
    {"excerpt_left_clipped": True}, {"excerpt_right_clipped": True},
])
def test_same_words_on_another_page_or_protected_passages_do_not_get_replaced(field):
    rows = _rows()
    rows[2]["meta"].update(field)
    assert _choose(rows) == [1, 2, 3, 4]


def test_no_substitution_for_a_weak_out_of_scope_or_stale_alternative():
    for candidate in [
        _hit("An outline for this unrelated topic contains no information about either requested property.", 6),
        _hit(_ALT, 6, source_path="elsewhere.md"), _hit(_ALT, 6, evidence_ready=False),
        _hit(_ALT, 6, local_companion_of=1), _hit(_ALT, 6, excerpt_left_clipped=True),
        _hit(_FIRST, 3), {**_hit(_ALT, 6), "text": "No longer present"},
    ]:
        rows = _rows()
        rows[4] = candidate
        assert _choose(rows) == [1, 2, 3, 4]
    assert _choose(_rows()[:4]) == [1, 2, 3, 4]
