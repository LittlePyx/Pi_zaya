from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from kb import product_query_policy
from kb.agent import runner, tools
from kb.multi_evidence_retrieval import search_hits_with_fallback, split_subquestions
from kb.retrieval_terms import read_terms, save_terms
from kb.retriever import BM25Retriever


def _row(path, cid, text, score=3.0):
    return {"id": cid, "text": text, "score": score,
            "meta": {"source_path": path, "chunk_id": cid, "page_start": 9, "page_end": 9}}


class _Channel:
    def __init__(self, main, extra):
        self.main = main
        self.extra = extra
        self.calls = []

    def search(self, query, top_k=6):
        self.calls.append(query)
        return (self.main if len(self.calls) == 1 else self.extra)[:top_k]


@pytest.mark.parametrize("k", [6, 10, 20])
def test_broad_query_reserves_subquestion_evidence_before_the_diversification_cap(k, monkeypatch):
    monkeypatch.setattr(product_query_policy, "deterministic_query_variants", lambda _: [])
    q = "What is the aperture diameter? What is the detector latency?"
    rows = [_row("one.md", str(i), f"The aperture diameter measured {i} mm.") for i in range(1, 186)]
    missing = _row("two.md", "1", "The measured detector latency was 67 ps.", score=876)
    excluded = _row("other.md", "2", "The measured detector latency was 50 ps.")
    excluded["meta"]["evidence_ready"] = False
    zero = _row("other.md", "3", "The detector latency was 0.", score=0)
    main = [zero, *rows, missing]
    before = copy.deepcopy(main)
    retriever = _Channel(main, [excluded, zero, missing, missing])
    hits, scores, _, _, variants = search_hits_with_fallback(q, retriever, k, None, allow_translate=False,
                                                            whole_library=True)
    assert variants == [q] and retriever.calls == [q, "What is the detector latency"]
    assert hits[0]["meta"]["source_path"] == "one.md"
    assert any(h["meta"]["source_path"] == "two.md" for h in hits[:k])
    assert sum(h["meta"]["source_path"] == "two.md" for h in hits) == 1
    assert not any(h["meta"]["source_path"] == "other.md" for h in hits)
    assert scores == [hit["score"] for hit in hits] and all(0 < score < 1 for score in scores)
    assert main == before and missing["score"] == 876


def test_covered_second_clause_needs_no_extra_index_pass_but_scattered_words_do(monkeypatch):
    monkeypatch.setattr(product_query_policy, "deterministic_query_variants", lambda _: [])
    q = "What limits sensor sensitivity? What is the sample frequency?"
    first = _row("one.md", "a", "The dark environment limits sensor sensitivity.")
    target = _row("one.md", "b", "The sample frequency was 17 kHz.")
    complete = _Channel([first, target], [])
    search_hits_with_fallback(q, complete, 6, None, allow_translate=False)
    assert complete.calls == [q]
    noise = _row("one.md", "c", "The sample is stable. " + "Different instrument. " * 34
                 + "We record the laser frequency at 50 Hz.")
    partial = _Channel([first, noise], [target])
    hits, *_ = search_hits_with_fallback(q, partial, 6, None, allow_translate=False)
    assert partial.calls == [q, "What is the sample frequency"]
    assert any(h["text"] == target["text"] for h in hits)


def test_formatting_and_guard_instructions_do_not_start_extra_searches():
    assert split_subquestions("How is the lens aligned? Keep the order explicit.") == []
    assert split_subquestions("相机帧率如何测量？请核对原文，不要假设。") == []
    q = "What is the camera exposure? How long is the delay? Do not assume equal values."
    assert split_subquestions(q) == ["What is the camera exposure", "How long is the delay"]


def test_numbered_statement_uses_its_actual_label_instead_of_a_nearby_mention(monkeypatch, tmp_path):
    from kb.agent.local_passage import prepare_local_passages
    from kb.excerpt_boundaries import displayed_excerpt, numbered_labels, statement_start

    q = "引理 7.2 有什么适用条件？请核对具体假设。"
    body = "Lemma 7.2. Assume the observations are independent within each group."
    rows = [_row("first.md", str(i), txt) for i, txt in enumerate((
        "We refer readers to Lemma 7.2.", "Proof of Lemma 7.2. This calculation uses the sample means.",
        "Lemma 7.21. A different statement.", "Lemma 7.2.1. A separate lemma.",
        "Observation model.\n" + body + " We then introduce the estimator.",
    ))]
    rows += [_row("first.md", str(i+10), f"Another control condition is discussed in item {i}.") for i in range(24)]
    rows += [_row("other.md", "7", "Lemma 7.2. Assume a different population for this example.")]
    monkeypatch.setattr(tools, "load_all_chunks", lambda _: rows)
    labels = numbered_labels(q)
    assert labels == ["lemma 7.2"] and not numbered_labels("What follows?\nQUERY SCOPE: Lemma 9")
    assert all(statement_start(h["text"], labels) is None for h in rows[:4])
    selected = tools.retrieve_evidence(q, db_dir=tmp_path, source_paths=["first.md"])
    assert selected["hits"][0]["id"] == "4"
    hits = prepare_local_passages(selected["hits"], q, selected["query_variants"], [])
    first = hits[0]["meta"]
    assert displayed_excerpt(first["local_evidence_excerpt"], first) == body
    answer = tools._fallback_grounded_answer(q, hits)
    assert body.rstrip(".") in answer and "different population" not in answer
    assert numbered_labels("定理 1 和推论 3.2") == ["theorem 1", "corollary 3.2"]


def test_contextual_alias_reaches_local_index_only_in_both_modes(tmp_path, monkeypatch):
    rows = [_row("a.md", "a", "SPAD timing jitter for the pulse detector was 8 ps.")]
    rows += [_row("a.md", str(i), f"The study documented independent controls for sample {i}.")
             for i in range(30)]
    monkeypatch.setattr(tools, "load_all_chunks", lambda _: rows)
    local, remote = [], []
    original = BM25Retriever.search

    def search(self, text, top_k=6):
        local.append(text)
        return original(self, text, top_k=top_k)

    monkeypatch.setattr(BM25Retriever, "search", search)
    monkeypatch.setattr(product_query_policy, "translate_query_for_search", lambda _, q: remote.append(q))
    save_terms(tmp_path, [["时间抖动", "timing jitter", "TJ"], ["离线", "unused alias"]], read_terms(tmp_path)["revision"])
    other = tmp_path / "unrelated"
    save_terms(other, [["时间抖动", "unexpected alias"]], read_terms(other)["revision"])
    query = "SPAD 探测器在弱光下的时间抖动受什么限制？"
    settings = SimpleNamespace(db_dir=other)
    for scope, paths in [("library", None), ("current_paper", ["a.md"])]:
        local.clear()
        remote.clear()
        result = tools.retrieve_evidence(query, db_dir=tmp_path, settings=settings, source_paths=paths)
        assert any("SPAD" in p and "timing jitter" in p and "弱光" in p for p in local)
        assert remote == [query] and not any("unexpected" in p or "unused" in p for p in local)
        assert result["hits"][0]["id"] == "a"
        _, confidence = runner._prepare_scoped_evidence(query, result["hits"], result, {"query_scope": scope},
                                                        tmp_path, settings)
        assert confidence["usable_hits"]
        metadata = [result["query_variants"], result["used_query"], runner._public_retrieval_confidence(confidence),
                    *(h.get("_expansion_variants") for h in result["hits"])]
        assert not any(term in json.dumps(metadata) for term in ("timing", "jitter", "unused alias", "TJ"))


def test_basket_recovers_only_starved_source_and_keeps_equivalent_paths_in_the_same_group(tmp_path, monkeypatch):
    a = _row("papers/a.md", "a", "We tested the oscillator this morning.")
    alias = _row("papers\\a.md", "b", "Measured oscillator frequency was 80 Hz.")
    b = _row("papers/b.md", "a", "Measured oscillator frequency was 90 Hz.")
    other = _row("papers/other.md", "a", "Other instrument.")
    queries = []

    def local(query, retriever, k, settings, **kwargs):
        queries.append([row["meta"]["source_path"] for row in retriever._chunks])
        assert not kwargs["allow_translate"] and not kwargs["allow_expand"]
        return [b], [b["score"]], query, False, [query]

    monkeypatch.setattr(tools, "search_hits_with_fallback", local)
    rows = tools._balanced_scoped_hits([[a, alias], [b]], [alias, other, a], query="oscillator frequency",
                                      top_k=3, lookup_terms=[], db_dir=tmp_path)
    assert queries == [["papers/b.md"]]
    assert [r["text"] for r in rows] == [alias["text"], b["text"], a["text"]]
    assert all(0 < row["score"] < 1 for row in rows)
    assert b["score"] == a["score"] == 3.0
