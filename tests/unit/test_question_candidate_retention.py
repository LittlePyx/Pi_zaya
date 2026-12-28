"""A strong topic match must not displace evidence for a measurement."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.agent import question_candidates as qc
from kb.agent.local_passage import prepare_local_passages

_QUESTIONS = ("Atlas 的训练集和测试集各有多少对图像？", "作者如何进行特征融合？", "Nova 的学习率是多少？")
_LEAD = "The paper presents a method for restoring the input."


def _row(i, text=_LEAD):
    return {"id": str(i), "text": text, "score": 0.16, "meta": {
        "source_path": "study.md", "chunk_id": str(i), "page_start": 3, "page_end": 3,
    }}


def _merge(monkeypatch, tmp_path, query, sentence):
    base = [_row(i) for i in range(6)]
    base[-1] = _row("prior", "We set the initial learning rate of Nova to 0.0003.")
    candidate = _row("extra", sentence)
    before = deepcopy([base, candidate])

    def lookup(part, *args):
        return [(candidate, sentence)] if part.text + "？" == _QUESTIONS[0] else []

    monkeypatch.setattr(qc, "_passages", lookup)
    hits = qc.merge_question_candidates(query, base, None, tmp_path, 6, [])
    assert before == [base, candidate]
    assert len(hits) == 6 and hits[-1] is base[-1]
    return hits, base


@pytest.mark.parametrize("other", [
    "Qualitative results on the Atlas dataset [17] test split.",
    "The Atlas-X dataset contains 420 training pairs and 108 test pairs.",
    "We train on the Atlas dataset. Orion contains 420 training pairs and 108 test pairs.",
    "Table 9. Atlas training and testing datasets are shown in Figure 2.",
    "We report the Atlas training and testing datasets used in 2023.",
    "We compare two models on the Atlas training and testing datasets.",
    "We evaluate Atlas training and test pairs at 12 frames per second.",
    "We present Atlas training and test image pairs in Appendix 2.",
    "To train on Atlas images, we use a batch size of 512 across training and test pairs.",
    "We show the Atlas training and testing datasets. We trained for 90 epochs.",
])
def test_only_citations_or_other_sentence_numbers_do_not_win(monkeypatch, tmp_path, other):
    for order in permutations(_QUESTIONS):
        hits, original = _merge(monkeypatch, tmp_path, "".join(order), other)
        assert hits == original


@pytest.mark.parametrize("answer", [
    "The Atlas dataset contains 420 training pairs and 108 test pairs.",
    "The Atlas dataset contains 2023 training pairs and 1998 test pairs.",
])
def test_a_bound_pair_count_can_take_a_redundant_position(monkeypatch, tmp_path, answer):
    question = "".join(_QUESTIONS)
    hits, _ = _merge(monkeypatch, tmp_path, question, answer)
    assert hits[4]["id"] == "extra"
    prepared = prepare_local_passages(hits, question, [], [])
    assert prepared[4]["meta"]["local_evidence_excerpt"] == answer


@pytest.mark.parametrize("ambiguous", [
    "We train Orion with a batch size of 64 images.",
    "We never train Nova with a batch size of 64 images.",
    "While Nova was trained previously, we train Orion with a batch size of 64 images.",
    "We train Nova-X and Nova with batch size 64 and 32 respectively.",
])
def test_independent_lookup_skips_only_a_bound_simple_value(monkeypatch, tmp_path, ambiguous):
    calls = []
    questions = (*_QUESTIONS[:2], "Nova 训练时的批量大小是多少？")
    rows = [_row(i) for i in range(6)]
    rows[0] = _row("p", "We train Nova with a batch size of 64 images.")

    def lookup(part, *args):
        calls.append(part.text + "？")
        return []

    monkeypatch.setattr(qc, "_passages", lookup)
    qc.merge_question_candidates("".join(questions), rows, None, tmp_path, 6, [])
    assert calls == list(questions[:2])
    calls.clear()
    rows[0] = _row("p", ambiguous)
    qc.merge_question_candidates("".join(questions), rows, None, tmp_path, 6, [])
    assert calls == list(questions)


def test_only_trailing_duplicates_can_skip_preview(monkeypatch, tmp_path):
    first = _row("a")
    other = _row("b")
    last = _row("c")
    part = qc.complete_questions("".join(_QUESTIONS))[0]
    seen = []

    def search(*args, **kwargs):
        return [first, other, last], [1, 1, 1], "topic", False, []

    def prepare(hits, *args):
        seen.append(hits)
        return hits

    monkeypatch.setattr(qc, "search_hits_with_fallback", search)
    monkeypatch.setattr(qc, "prepare_local_passages", prepare)
    known = {qc.candidate_identity(first), qc.candidate_identity(last)}
    qc._passages(part, None, tmp_path, 6, known)
    assert seen == [[first, other]]
    known.add(qc.candidate_identity(other))
    assert qc._passages(part, None, tmp_path, 6, known) == []
    assert len(seen) == 1
