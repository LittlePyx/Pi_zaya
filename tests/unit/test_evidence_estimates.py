from __future__ import annotations

from copy import deepcopy

import pytest

from kb.agent.local_passage import prepare_local_passages
from kb.evidence_page_spans import rank_page_spans
from kb.evidence_priorities import focused_candidates, passage_features as features
from kb.evidence_questions import question_parts

_QUERY = "How was the probe deployed? What total surface flux was estimated in the control group?"
_FIRST = "We recorded total surface flux (TSF)."
_OTHER = "The normal control group (NCG) was monitored for ten days."
_REPORT = "TSF in the NCG was 8.4 ± 0.5 W/m2, with systematic errors excluded."


def _row(text, n=1, **meta):
    return {"id": str(n), "text": text, "meta": {
        "source_path": "measure.md", "page_start": 3, "page_end": 3, "chunk_id": str(n), **meta,
    }}


def _rank(rows, q=_QUERY):
    parts = question_parts(q)
    scores = [[0.] * len(parts) for _ in rows]
    return rank_page_spans(parts, rows, scores, [{} for _ in parts])


def test_both_aliases_must_be_defined_on_the_same_page_and_bound_to_the_value():
    rows = [_row(_FIRST), _row(_OTHER + " " + _REPORT, 2)]
    start, end = _rank(rows)[1]
    assert rows[1]["text"][start:end] == _REPORT
    assert not _rank(rows, _QUERY.replace("surface flux", "surface area"))
    assert not _rank(rows, _QUERY.replace("control group", "control sites"))
    assert not _rank(rows, _QUERY.replace("total surface flux", "surface flux"))
    assert not _rank(rows, "How was total surface flux estimated? Which control group was observed?")


@pytest.mark.parametrize("meta", [
    {"page_start": 4, "page_end": 4}, {"page_end": 5}, {"structured_kind": "table"}, {"source_path": ""},
    {"heading_path": "References"}, {"source_path": "other.md"}, {"evidence_ready": False},
])
def test_out_of_scope_definitions_cannot_supply_an_expansion(meta):
    assert not _rank([_row(_FIRST, **meta), _row(f"{_OTHER} {_REPORT}", 2)])


@pytest.mark.parametrize("report", [
    "TSF and NCG were compared. The margin was 8.4 ± 0.5 W/m2.",
    "TSF in the NCG did not reach 8.4 ± 0.5 W/m2.",
    "TSF in the NCG was 8.4. The sediment rate was 4 ± 2.",
    "TSF in the NCG was 8.4 ± 0.5 W/m2 for the",
    "TSF in the NCG was 8.4 ± 0.5 W/m2, whereas TSF in LCG was 22 ± 4 W/m2.",
    f"~~~\n{_REPORT}\n~~~",
    f"The narrow control group (NCG) also participated. {_REPORT}",
    f"The low control group (LCG) also participated. {_REPORT}",
])
def test_ambiguous_or_incidental_numbers_cannot_win(report):
    assert not _rank([_row(f"{_FIRST} {_OTHER} {report}")])


def test_top_k_keeps_a_literal_measurement_without_writing_to_the_index():
    rows = [_row("The probe was deployed in a shallow stream."), _row(_FIRST, 2), _row("Another interval.", 3)]
    extra = _row(f"{_OTHER} {_REPORT}", 4)
    originals = deepcopy([*rows, extra])

    class Index:
        def paper_candidates(self, *args):
            return [extra], [{"measure.md": 0}, {"measure.md": 0}]

        passage_features = staticmethod(features)

    merged, _, order = focused_candidates(
        _QUERY, Index(), rows, [5, 3, 2], [0, 1, 2], top_k=3, slots={},
    )
    hits = prepare_local_passages([merged[i] for i in order[:3]], _QUERY, [], [])
    assert hits[0]["id"] == "1"
    hit = next(h for h in hits if h["id"] == "4")
    assert hit["meta"]["local_evidence_excerpt"] == _REPORT
    assert "_page_span" not in hit
    assert [*rows, extra] == originals


def test_stored_offsets_cannot_be_used_as_ranker_decisions():
    q = "How was the probe deployed? Which devices recorded the measurements?"
    lead = "An unrelated remark."
    target = "The probe was deployed manually and the devices recorded the measurements."
    row = _row(f"{lead} {target}")
    row["_page_span"] = [0, len(lead)]
    hit, = prepare_local_passages([row], q, [], [])
    assert hit["meta"]["local_evidence_excerpt"] == target
    assert "_page_span" not in hit
