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
