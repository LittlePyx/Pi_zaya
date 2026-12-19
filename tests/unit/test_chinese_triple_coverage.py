"""Cross-language evidence must be bound to the question, page and visible sentence."""
from __future__ import annotations

from copy import deepcopy

import pytest

from kb.agent import runner
from kb.evidence_questions import concepts, excerpt_words
from kb.multi_evidence_retrieval import _fanout_subquestion_hits
from kb.retriever import BM25Retriever
from tools.research_qa.audit_chinese_triples import ORDERS, summarize

QUERY = "用什么优化器和学习率是多少？如何分配训练样本？使用哪些质量指标？"


def _hit(i, text, **meta):
    return {"text": text, "id": str(i), "score": 0.02,
            "meta": {"page_start": i, "page_end": i, "source_path": "study.md", "chunk_id": str(i),
                     "local_evidence_excerpt": text, **meta}}


def test_local_forms_use_one_bounded_probe_per_question(monkeypatch):
    index = BM25Retriever([_hit(1, "Multiple datasets and benchmarks.")])
    probes = []
    monkeypatch.setattr(index, "search", lambda q, top_k: probes.append((q, top_k)) or [])
    _fanout_subquestion_hits("用了哪些数据集？哪些指标衡量质量？训练多少轮数？", index, [], [],
                             top_k=6, db_dir=None, probes_used=[])
    assert [k for q, k in probes] == [12] * 3
    assert "datasets" in probes[0][0] and "metrics" not in probes[0][0]
    assert "metrics" in probes[1][0] and "datasets" not in probes[1][0]
    assert "pretraining" in concepts(excerpt_words("A pre-trained encoder."))
    assert "train" not in concepts(excerpt_words("A pre-trained encoder."))


def _usable(hit, scope="current_paper"):
    return runner._assess_retrieval_confidence(
        QUERY, [hit], scope_context={"query_scope": scope}, local_passages=True,
    )["usable_hits"]


@pytest.mark.parametrize("text", [
    "We set the optimizer learning rate to 0.002.",
    "The quality metrics are RMSE and MAE.",
])
def test_fused_hits_with_concrete_details_stay_local(text):
    row = _hit(1, text)
    before = deepcopy(row)
    assert _usable(row) == [row] and row == before
    for scope in ("library", "basket"):
        assert not _usable(row, scope)
    assert not _usable(dict(row, score=0))
    for change in ({"page_end": 2}, {"evidence_ready": False}, {"excerpt_right_clipped": True},
                   {"local_table_row": True}, {"local_evidence_excerpt": text + " Extra."}):
        assert not _usable(_hit(1, text, **change))


@pytest.mark.parametrize("text", [
    "We use an optimizer. The learning rate was 0.002.",
    "The optimizer and learning rate are in the appendix.",
    "Quality metrics are in the appendix. RMSE and MAE improved.",
    "The optimizer was compared across 3 learning rate schedules.",
])
def test_no_cross_sentence_or_unrelated_value_admission(text):
    assert not _usable(_hit(1, text))


def test_stability_tracks_goal_identity_even_when_counts_do_not_change():
    rows = {"single": {"shown": [1, 1, 1]}, **{o: {"shown": [1, 1, 0]} for o in ORDERS}}
    rows["321"] = {"shown": [1, 0, 1]}
    totals = summarize({"demo": rows}, "shown")
    assert totals["varying_papers"] == totals["lost_from_single"] == 1
    assert totals["all_orders"] == 12 and not totals["always_complete"]
