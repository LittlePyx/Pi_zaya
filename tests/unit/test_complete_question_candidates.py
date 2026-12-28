"""Independent queries cannot change the paper, evidence bounds or citation budget."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.agent import question_candidates as qc
from kb.agent.local_passage import prepare_local_passages
from kb.evidence_questions import complete_questions

_ASK = ("在 Atlas 中，网络如何整合注意力特征？", "Nova 的批量大小是多少？", "Zeta 的初始学习率是多少？")
_QUERY = "".join(_ASK)
_SENTENCE = "We train Zeta with an initial learning rate of 0.0003."
_WEAK = "We provide background and an overview of the related work."


def _hit(cid, text=_WEAK, **meta):
    return {"id": cid, "text": text, "score": 0.2,
            "meta": {"chunk_id": cid, "source_path": "study.md", "page_start": 1, "page_end": 1, **meta}}


def _rows():
    return [_hit(str(i)) for i in range(6)]


def test_whole_question_preserves_conditions_and_no_subject_inheritance():
    parts = complete_questions(_QUERY)
    assert [p.text + "？" for p in parts] == list(_ASK)
    assert parts[0].names == ("atlas",) and not any(p.context for p in parts)
    assert not complete_questions(_ASK[0] + _ASK[0] + _ASK[2])
    assert not complete_questions(_QUERY[:-1])
    assert not complete_questions("a" * 1601 + _QUERY)


@pytest.mark.parametrize("prefix", ["其余", "按顺序", "它的", "先问", "上述", "再问", "上一个问题", "前者", "“原句”"])
def test_dependent_triples_never_run_three_independent_lookups(prefix):
    assert not complete_questions(_ASK[0] + prefix + _ASK[1] + _ASK[2])


def test_one_lookup_per_whole_question_no_mutation_or_repeated_chunk(monkeypatch, tmp_path):
    extra = _hit("det", _SENTENCE)
    original = _rows()
    before = deepcopy([original, extra])
    calls = []

    def search(q, retriever, limit, settings, **kw):
        calls.append(q)
        assert limit == 6 and kw["current_paper"] and not kw["allow_translate"] and not kw["allow_expand"]
        return [extra, extra], [0.2, 0.2], q, False, []

    monkeypatch.setattr(qc, "search_hits_with_fallback", search)
    for order in permutations(_ASK):
        calls.clear()
        question = "".join(order)
        added = qc.merge_question_candidates(question, original, None, tmp_path, 6, [])
        assert calls == list(order)
        assert added[:4] == original[:4] and len(added) == 6
        assert [h["id"] for h in added].count("det") == 1
        prepared = prepare_local_passages(added, question, [], [])
        result = next(h for h in prepared if h["id"] == "det")
        assert result["meta"]["local_evidence_excerpt"] == _SENTENCE
        assert "_page_span" not in result and result["score"] == extra["score"]
        assert [original, extra] == before


@pytest.mark.parametrize("change", [
    {"source_path": "unselected.md"}, {"page_end": 2}, {"chunk_id": ""},
    {"structured_kind": "table"}, {"evidence_ready": False}, {"local_table_row": True},
])
def test_proposals_must_be_from_the_same_eligible_page(monkeypatch, tmp_path, change):
    other = _hit("x", _SENTENCE, **change)
    monkeypatch.setattr(qc, "_passages", lambda *args: [(other, _SENTENCE)])
    original = _rows()
    assert qc.merge_question_candidates(_QUERY, original, None, tmp_path, 6, []) == original


def test_single_lookup_failure_or_no_safe_slot_preserves_joint_hits(monkeypatch, tmp_path):
    def fail(*_):
        raise TimeoutError()

    monkeypatch.setattr(qc, "_passages", fail)
    hits = _rows()
    assert qc.merge_question_candidates(_QUERY, hits, None, tmp_path, 6, []) is hits
    monkeypatch.setattr(qc, "_passages", lambda *args: pytest.fail("unexpected extra lookup"))
    assert qc.merge_question_candidates(_QUERY, hits[:4], None, tmp_path, 4, []) == hits[:4]
    hits[-1] = _hit("x", "The measured operating frequency was 13 GHz.")
    hits[-2] = _hit("y", "The actual average latency was 15 ms.")
    assert qc.merge_question_candidates(_QUERY, hits, None, tmp_path, 6, []) is hits
