"""Compound answers must keep experimental conditions, source identity, and citation limits."""
from __future__ import annotations

import re
from copy import deepcopy

import pytest

from api.local_evidence_render import build_local_evidence_system_a_plan, render_local_excerpts
from kb.agent import runner
from kb.agent.companion_passages import companion_passages, visible_companions
from kb.agent.excerpt_context import prose_ranges
from kb.agent.local_passage import prepare_local_passages
from kb.agent.tools import _fallback_grounded_answer
from kb.evidence_fields import period_phases, without_references
from kb.evidence_method_balance import balance_methods
from kb.evidence_methods import method_requests
from kb.evidence_precision import cited_passage
from kb.evidence_questions import question_parts

_PERIOD_Q = "光谱实验的训练集覆盖哪些年份？验证集与测试集的时间划分是什么？"
_PERIODS = (
    "Our training dataset contains scans from the years 1994 to 2001. "
    "The validation dataset includes scans from 2002 through 2006. "
    "The testing dataset covers the years 2007 and 2008."
)


def _hit(key: int, text: str, *, path="ocean.md", **extra):
    return {"text": text, "id": str(key), "score": 12 - key, "meta": {
        "chunk_id": f"key-{key}", "source_path": path, "page_start": 3, "page_end": 3, **extra,
    }}


def test_periods_and_citations_do_not_exchange_roles():
    text = "We used a training set from 2002 to 2006 (Yin, 2012), as shown in Figure 5."
    cleaned = without_references(re.compile(r"\b(?:19|20)\d{2}\b|Figure \d+"), text, " ")
    assert "2002 to 2006" in cleaned and "2012" not in cleaned and "Figure" not in cleaned
    assert period_phases(text) == {"training"}
    assert not period_phases("Training was described by Lee (2004) and Reed [2005–2006].")
    assert not period_phases("We calibrated from 2003 to 2008. We then developed our test dataset.")
    assert period_phases("We calculated new validation scores for the 1996–2001 data.") == {"validation"}
    assert period_phases("训练集覆盖2019年至2021年。") == {"training"}


def test_local_period_series_keeps_all_three_splits_and_same_page():
    lead = "A training set is discussed in Table 2 with additional test data (Smith, 2014). "
    rows = [_hit(1, lead + _PERIODS)]
    original = deepcopy(rows)
    passage, = prepare_local_passages(rows, _PERIOD_Q, [], [])
    assert cited_passage(passage) == _PERIODS and not passage["meta"].get("local_excerpt_gaps")
    assert rows == original
    for hit in (_hit(1, _PERIODS, page_end=4), _hit(1, _PERIODS.replace(" The validation", "\n\n## Other\nThe validation"))):
        result, = prepare_local_passages([hit], _PERIOD_Q, [], [])
        assert not ("1994" in cited_passage(result) and "2008" in cited_passage(result))


def test_a_scientific_exponent_can_be_followed_by_a_pdf_footnote_marker():
    text = "We set the tolerance above 4e-6.2 This bound was tested in a pilot study."
    assert [text[a:b] for a, b in prose_ranges(text)] == [
        "We set the tolerance above 4e-6.", "2 This bound was tested in a pilot study.",
    ]
    decimal = "Section 1.2 This threshold was 4.2 for all runs."
    assert list(prose_ranges(decimal)) == [(0, len(decimal))]


_PRIMARY = "The sampling fraction of oxygen sensors in our field study was 63% at low tide."
_SECONDARY = "Assuming fixed salinity, the pressure constant was 108.6 ± 0.2 Pa."
_QUERY = "Which sampling fraction of oxygen sensors was used? What pressure constant and uncertainty were reported?"


def _passages():
    body = _PRIMARY + " Only the corrected station used a different reference value. " + _SECONDARY
    texts = [body, "Coastal oxygen observations are described in Section 2.",
             "The station was built ten years before the pilot measurements.",
             "Introduction to pressure and temperature measurements.",
             "The oxygen experiment was repeated.", "Weather during the study was mild."]
    return [_hit(i, s, local_evidence_excerpt=s if i else _PRIMARY) for i, s in enumerate(texts)]


def test_independent_slot_respects_the_same_exact_chunk_and_reopens_both_bullets():
    hits = _passages()
    initial = deepcopy(hits)
    packed = companion_passages(_QUERY, hits)
    assert hits == initial and len(packed) == len(hits)
    companions = [h for h in packed if h["meta"].get("local_companion_of")]
    second, = companions
    assert second["id"] == hits[0]["id"] and second["meta"]["chunk_id"] == hits[0]["meta"]["chunk_id"]
    assert second["meta"]["source_path"] == hits[0]["meta"]["source_path"]
    assert second["text"] == hits[0]["text"] and cited_passage(second) == _SECONDARY
    assert cited_passage(packed[0]) == _PRIMARY and "local_excerpt_gaps" not in second["meta"]
    answer = _fallback_grounded_answer(_QUERY, packed)
    assert _PRIMARY.rstrip(".") in answer and _SECONDARY.rstrip(".") in answer and answer.count("\n- ") == 4
    numbered, plan, paths = build_local_evidence_system_a_plan(packed)
    rec = {"id": 8, "role": "assistant", "content": answer, "meta": {
        "local_evidence_only": True, "refs_user_msg_id": 7, "canonical_hit_paths": paths,
        "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
    }}
    render_local_excerpts(rec, {"hits": numbered, "prompt": _QUERY}, 8, 7, "en", {"id": 7, "role": "user", "content": _QUERY})
    cards = rec["meta"]["paper_guide_contracts"]["render_packet"]["cite_details"]
    anchors = {c["reader_evidence_quote"]: c["anchor"] for c in cards}
    assert anchors[_PRIMARY] != anchors[_SECONDARY]


@pytest.mark.parametrize("reason", ["multi_page", "phrase", "other_source", "hidden", "structured", "duplicate", "fixed",
                                    "not_measured", "other_variable", "code", "numbered"])
def test_no_extra_support_from_unavailable_or_incompatible_evidence(reason):
    hits = _passages()
    query = _QUERY
    if reason == "other_source":
        for hit in hits[1:]:
            hit["meta"]["source_path"] = "unrelated.md"
    elif reason == "duplicate":
        hits[-1] = _hit(7, _SECONDARY, local_evidence_excerpt=_SECONDARY)
    elif reason == "not_measured":
        hits[0]["text"] = hits[0]["text"].replace("108.6 ± 0.2 Pa", "unknown")
    elif reason == "other_variable":
        hits[0]["text"] = hits[0]["text"].replace("pressure constant was", "pressure constant was unknown; salinity was")
    elif reason == "code":
        hits[0]["text"] = hits[0]["text"].replace(_SECONDARY, "~~~\n" + _SECONDARY + "\n~~~")
    elif reason == "numbered":
        query += " See Theorem 2."
    else:
        hits[0]["meta"].update({
            "multi_page": {"page_end": 5}, "hidden": {"evidence_ready": False},
            "structured": {"structured_kind": "table_row"}, "phrase": {"local_phrase_match": True},
            "fixed": {"citation_plan_evidence_quote": _PRIMARY},
        }[reason])
    assert companion_passages(query, hits) == hits


def test_companion_slots_cannot_promote_a_forged_cross_source_pointer():
    rows = _passages()
    rows[-1] = _hit(0, rows[0]["text"], path="other.md", local_evidence_excerpt=_SECONDARY, local_companion_of=1)
    visible = list(enumerate(rows[:4], 1))
    assert visible_companions(_QUERY, rows, visible) == visible


def test_glossary_and_model_turns_never_allocate_a_new_local_slot(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "companion_passages", lambda *args: pytest.fail("must not run"))
    for aliases, exact, cfg in [(["sensor"], False, None), ([], True, None), ([], False, type("S", (), {"text_api_key": "stub"})())]:
        monkeypatch.setattr(runner, "local_term_expansion", lambda *_, a=aliases, e=exact: (a, e))
        runner._prepare_scoped_evidence(_QUERY, _passages(), {}, {"query_scope": "library"}, tmp_path, cfg)


def test_single_paper_method_slots_keep_original_lead_and_cover_both_requests():
    q = "Which dataset is used? What evaluation metrics are reported?"
    texts = ["The paper surveys metrics and datasets for detection."] + [
        f"Dataset availability is discussed in Section {n}." for n in range(1, 6)
    ] + ["We evaluate on the Aurora dataset with 2000 images in the training and test sets.",
         "We report evaluation metrics including precision, recall and F1 for all detectors."]
    rows = [_hit(i, t) for i, t in enumerate(texts)]
    original = deepcopy(rows)
    order = list(range(len(rows)))
    def rank(limit=6, question=q):
        return balance_methods(question_parts(question), method_requests(question), rows, order, limit)
    ranked = rank()
    assert ranked[0] == 0 and {6, 7} <= set(ranked[:4]) and sorted(ranked) == order
    assert rows == original and rank(3) == order and rank(question="Which dataset is used?") == order
    assert rank(question="When did training begin? What is the initial learning rate?") == order
    assert rank(question="Which dataset is used? Which metrics are cited by other papers?") == order
    rows[-1]["meta"]["evidence_ready"] = False
    assert rank() == order
