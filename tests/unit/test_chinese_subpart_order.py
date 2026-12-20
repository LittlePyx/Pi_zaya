"""Slot order must not change which subject a follow-up refers to."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations
from types import SimpleNamespace

import pytest

from kb import multi_evidence_retrieval as retrieval
from kb.evidence_questions import question_parts
from kb.retriever import BM25Retriever


CLAUSES = ("Atlas 相机的曝光时间是多少？", "传感器的温度是多少，波长是多少？", "Sirius 的学习率是多少？")


def _hits():
    sentences = [
        "The overall system performed successfully.", "The Atlas camera exposure time was 25 ms.",
        "We maintained a sensor temperature of 18 °C.", "The light source wavelength was 852 nm.",
        "Sirius uses a learning rate of 0.002.", "Each Atlas camera has an exposure time of 30 ms.",
        "The sensor temperature was 35 °C outdoors.", "A light source at a wavelength of 750 nm was added.",
        "Sirius uses a learning rate of 0.003.",
    ]
    return [{"id": str(i), "text": s, "meta": {"chunk_id": str(i), "source_path": "study.md"}}
            for i, s in enumerate(sentences)]


def test_split_question_ties_keep_the_original_prompt_and_context(monkeypatch):
    hits = _hits()
    before = deepcopy(hits)
    index = BM25Retriever(hits)
    probes = []

    def product(query, *args, **kwargs):
        probes.append(query)
        return hits, [1.0] * len(hits), query, False, []

    # Give all six requests the very same candidates. Test competition for
    # slots separately from the index and later sentence-level promotions.
    monkeypatch.setattr(retrieval, "_product_search", product)
    monkeypatch.setattr(retrieval, "_fanout_subquestion_hits", lambda q, r, h, s, **kw: (h, s))
    monkeypatch.setattr(retrieval, "focused_candidates", lambda q, r, h, s, o, **kw: (h, s, o))
    prompts = ["".join(order) for order in permutations(CLAUSES)]

    def ranks(query, settings=None, **kwargs):
        rows, *_ = retrieval.search_hits_with_fallback(query, index, 6, settings, **kwargs)
        return tuple(row["id"] for row in rows[:6])

    assert {ranks(q, current_paper=True) for q in prompts} == {tuple("012345")}
    assert probes == prompts
    assert question_parts(probes[0])[1].context == ("atlas",)
    assert question_parts(probes[-1])[1].context == ("sirius",)
    ordered = prompts[-1]
    expected = ranks(ordered, full_library=True)
    assert expected != tuple("012345")
    assert ranks(ordered, current_paper=True, local_terms=["channel"]) == expected
    assert ranks(ordered, SimpleNamespace(text_api_key="configured"), current_paper=True) == expected
    assert hits == before


@pytest.mark.parametrize("phrase", ["对比实验中", "与 Atlas 和 Sirius 相比", "与其他光谱方法相比"])
def test_local_comparison_cues_affect_only_the_slot_tiebreak(phrase):
    prompt = CLAUSES[2] + phrase + CLAUSES[1] + CLAUSES[0]
    assert retrieval._lookup_order(prompt) == (prompt, True)
    assert retrieval.independent_lookup(prompt) == prompt


@pytest.mark.parametrize("phrase", [
    "依次", "按顺序", "其余模型", "其中", "该模型", "比较二者", "与前者相比", "与它相比", "与上述方法相比",
    "与其他方法相比，先问", "对比实验中，请核对",
    "与其余方法相比", "与二者相比", "与前述两种模型相比", "按提问顺序", "按照原来的次序", "保持原序",
])
def test_explicit_order_and_referents_are_preserved(phrase):
    prompt = CLAUSES[2] + phrase + CLAUSES[1] + CLAUSES[0]
    assert retrieval._lookup_order(prompt) == (prompt, False)


def test_elliptical_question_does_not_activate_slot_tiebreak():
    prompt = CLAUSES[2] + "传感器温度呢？" + "Atlas 相机拍照时，曝光时间是多少？"
    assert retrieval._lookup_order(prompt) == (prompt, False)


def test_already_canonicalized_probes_do_not_get_a_second_tiebreak():
    clauses = [CLAUSES[0], "Vega " + CLAUSES[1], CLAUSES[2]]
    canonical = "".join(sorted(clauses))
    assert {retrieval._lookup_order("".join(p)) for p in permutations(clauses)} == {(canonical, False)}
