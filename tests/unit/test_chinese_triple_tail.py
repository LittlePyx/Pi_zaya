"""A comma inside one question must not consume the last question's local probes."""
from __future__ import annotations

from itertools import permutations
from types import SimpleNamespace

import pytest

from kb import multi_evidence_retrieval as retrieval
from kb.retriever import BM25Retriever

_TRIPLE = ("Atlas 的优化器是什么，学习率是多少？", "Zeta 使用哪些质量指标？", "相机如何标定，共用什么输入，输出哪些参数？")
_QUERY = "".join(_TRIPLE)


def _hit(cid, text, *, score=2.0, ready=True):
    return {"id": cid, "text": text, "score": score, "meta": {
        "chunk_id": cid, "source_path": "study.md", "page_start": 1, "page_end": 1, "evidence_ready": ready,
    }}


@pytest.fixture
def local_index(monkeypatch):
    primary = _hit("primary", "The study presents the overall design.")
    extra = _hit("answer", "The optical system outputs three calibration parameters.")
    index = BM25Retriever([primary, extra])
    probes = []

    def search(query, top_k):
        probes.append((query, top_k))
        if "输出哪些参数" in query:
            return [extra, _hit("zero", extra["text"], score=0), _hit("blocked", extra["text"], ready=False)]
        return []

    monkeypatch.setattr(index, "search", search)
    monkeypatch.setattr(retrieval, "_product_search", lambda q, *a, **kw: ([primary], [2.0], q, False, []))
    return index, probes


def test_last_clause_can_supply_a_positive_candidate_in_every_order(local_index):
    index, probes = local_index
    for clauses in permutations(_TRIPLE):
        query = "".join(clauses)
        probes.clear()
        hits, scores, used, _, variants = retrieval.search_hits_with_fallback(
            query, index, 6, None, current_paper=True,
        )
        assert used == query and not variants
        assert len(probes) == 6 and all(limit == 12 for _, limit in probes)
        assert sum("输出哪些参数" in text for text, _ in probes) == 1
        assert [h["id"] for h in hits] == ["primary", "answer"]
        assert len(scores) == 2 and min(scores) > 0


@pytest.mark.parametrize("prefix", ["按顺序", "先问", "与前者相比", "其余模型", "上述", "它的"])
def test_explicit_order_and_pronouns_keep_the_normal_fanout(local_index, prefix):
    index, probes = local_index
    retrieval.search_hits_with_fallback(prefix + _QUERY, index, 6, None, current_paper=True)
    assert len(probes) == 4 and not any("输出哪些参数" in q for q, _ in probes)


@pytest.mark.parametrize("scope", [
    {}, {"full_library": True}, {"current_paper": True, "source_slots": {"study.md": (0, 2)}},
    {"current_paper": True, "local_terms": ["private"]},
    {"current_paper": True, "settings": SimpleNamespace(text_api_key="configured")},
])
def test_no_extra_probes_outside_plain_single_paper_bm25(local_index, scope):
    index, probes = local_index
    retrieval.search_hits_with_fallback(_QUERY, index, 6, **{"settings": None, **scope})
    assert len(probes) == 4 and not any("输出哪些参数" in q for q, _ in probes)


def test_tail_respects_coverage_and_does_not_expand_glossary_budget(local_index, monkeypatch, tmp_path):
    index, probes = local_index
    lookups = []
    monkeypatch.setattr(retrieval, "local_term_queries", lambda db, q: lookups.append(q) or [])
    monkeypatch.setattr(retrieval, "local_contextual_term_queries", lambda db, q: [])
    monkeypatch.setattr(retrieval, "_covered", lambda q, pool: "输出哪些参数" in q)
    retrieval.search_hits_with_fallback(_QUERY, index, 6, None, local_db_dir=tmp_path, current_paper=True)
    assert len(probes) == 5 and not any("输出哪些参数" in q for q, _ in probes)
    assert lookups == [_QUERY, *retrieval.split_subquestions(_QUERY)]
