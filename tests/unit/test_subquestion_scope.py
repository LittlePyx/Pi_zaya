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
    assert numbered_labels("AsterNet命题1 与 posttheorem 7") == ["proposition 1"]


def test_numbered_claim_prefers_its_named_paper_and_other_comparison_sources(monkeypatch):
    from kb.agent.local_passage import prepare_local_passages
    from kb.excerpt_boundaries import numbered_labels, statement_sources

    query = "AsterNet 的命题 2 要求什么？OrbitNet 的实验设置相同吗？"
    rows = [
        _row("AsterNet/other.md", "other", "Proposition 2. We assume increasing variance. See AsterNet."),
        _row("papers/OrbitNet.md", "comparison", "Proposition 2. The OrbitNet experiment used a blue source."),
        _row("papers/2024-study.en.md", "primary", "Proposition 2. Assume all samples are independent."),
    ]
    rows[2]["meta"]["title"] = "AsterNet for independent samples"
    original = copy.deepcopy(rows)
    monkeypatch.setattr(product_query_policy, "deterministic_query_variants", lambda _: [])
    hits, _, _, _, variants = search_hits_with_fallback(query, _Channel(rows, []), 3, None, allow_translate=False)
    assert [h["id"] for h in hits] == ["primary", "comparison", "other"] and original == rows
    prepared = prepare_local_passages(hits, query, variants, [])
    assert [h["id"] for h in prepared if h["meta"].get("local_phrase_match")] == ["primary"]
    en = "What does Proposition 2 in AsterNet assume? Compare this to OrbitNet."
    for prompt in (query, query.replace(" 的", "的"), query.replace(" 的", ""), en, "AsterNet’s Proposition 2 and OrbitNet"):
        assert statement_sources(prompt, numbered_labels(prompt), rows) == [
            (False, []), (True, []), (True, ["proposition 2"]),
        ]
    assert statement_sources(query, numbered_labels(query), rows[:2]) == [(False, []), (True, [])]
    duplicate = _row("elsewhere/AsterNet.md", "ambiguous", rows[2]["text"])
    assert all(not labels for _, labels in statement_sources(query, numbered_labels(query), rows + [duplicate]))


def test_basket_tie_break_protects_lead_and_other_sources_and_only_uses_last_slot():
    from kb.evidence_rank_slots import balance_leaders, basket_slots

    groups = [[_row("a.md", "a", "one")], [_row("b.md", "b", "two")]]
    sources = {0: "a.md", 1: "a.md", 2: "b.md", 3: "a.md", 4: "a.md"}
    strengths = {1: 1, 2: 2, 3: 2, 4: 3}
    assert balance_leaders(strengths, sources, {}) == [0, 1, 2, 3, 4]
    assert balance_leaders(strengths, sources, basket_slots(groups, 5)) == [0, 1, 2, 4, 3]
    assert balance_leaders({**strengths, 4: 2}, sources, basket_slots(groups, 6)) == [0, 1, 2, 3, 4]
    assert balance_leaders(strengths, sources, basket_slots(groups, 8)) == [0, 1, 2, 3, 4]


def test_possessive_comparison_fills_spare_slots_from_an_existing_named_phrase():
    from kb.evidence_rank_slots import coordinated_topics
    from kb.multi_evidence_retrieval import _words, diversify_evidence

    query = "Compare Alpha's pulse sensor and Vega’s noise floor. How was the pulse sensor calibrated?"
    rows = [_row("a.md", str(i), "Alpha pulse sensor and Vega calibrated a pulse sensor.") for i in range(10)]
    rows += [_row("b.md", "missing", "For Vega the noise floor was lower during cooling.")]
    original = copy.deepcopy(rows)
    order = diversify_evidence(query, rows, top_k=6)
    assert order[0] == 0 and 10 in order[:6] and sorted(order) == list(range(11))
    assert original == rows and coordinated_topics(["Alpha and Vega's noise floor"], _words) == []
    assert coordinated_topics(["Alpha's pulse sensor and Vega's noise floor"], _words) == [["vega", "noise", "floor"]]
    assert 10 not in diversify_evidence("How was the sensor calibrated?\nQUERY SCOPE: " + query, rows, top_k=6)[:6]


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


def test_bilingual_probe_retains_native_evidence_amid_isolated_question_particles(monkeypatch):
    from kb.multi_evidence_retrieval import _fanout_subquestion_hits, _role_probe

    first = "相机使用什么设置测量的帧率是多少"
    ask = first + "？光源的频率是多少？"
    target = _row("lab.md", "lab", "A camera measurement showed a constant frame rate of 27 Hz. " + "Noise. " * 32)
    native = _row("native.md", "cn", "相机测量记录了稳定的帧率。")
    examples = [_row("examples.md", f"x{i}", f"例句{i} 你使用的是什么，是多少？") for i in range(16)]
    other = [_row("other.md", f"bg{i}", f"The other studies use different wavelengths {i}.") for i in range(190)]
    rows = [*examples, *other, target, native]
    retriever = BM25Retriever(rows)
    calls = []
    original = retriever.search

    def capture(probe, top_k):
        calls.append((probe, top_k))
        return original(probe, top_k=top_k)

    monkeypatch.setattr(retriever, "search", capture)
    hits, _ = _fanout_subquestion_hits(ask, retriever, [], [], top_k=6, db_dir=None, probes_used=[], full_library=True)
    assert len(calls) == 2 and all(k == 12 for _, k in calls)
    clean = calls[0][0]
    assert "相机" in clean and "测量" in clean and "帧率" in clean and "measurement" in clean and "frame rate" in clean
    assert "什么" not in clean and "多少" not in clean
    assert {"lab", "cn"} <= {h["id"] for h in hits}
    raw = _role_probe(first, ["measurement", "frame", "rate"], library_bm25=False)
    assert raw == first + " measurement frame rate"
    assert "lab" not in {h["id"] for h in original(raw, 12)}


@pytest.mark.parametrize("text, supplements", [
    ("文中使用什么相机拍摄", []),
    ("频率是多少", ["frequency"]),
    ("文中使用什么样的 SampleNet", ["learning", "rate"]),
    ("“如何使用相机”一节中的帧率是多少", ["frame", "rate"]),
    ("'使用记录'里的光源频率是多少", ["light", "source", "frequency"]),
])
def test_weak_or_literal_probes_keep_the_original_words(text, supplements):
    from kb.multi_evidence_retrieval import _role_probe

    for library in (True, False):
        assert _role_probe(text, supplements, library_bm25=library) == " ".join([text, *supplements])
