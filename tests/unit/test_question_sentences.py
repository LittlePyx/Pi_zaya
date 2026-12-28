"""Regression tests for separate per-question scoring and safe admission."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.agent.local_passage import prepare_local_passages
from kb.agent.question_admission import admit_sentences
from kb.agent.question_pool import QuestionPool
from kb.agent.question_sentences import rank_sentences
from kb.agent.tools import _extract_readable_evidence_sentence
from kb.evidence_questions import complete_questions

_ASK = ("TIDE 如何使用注意力模块融合空间特征？", "训练 TIDE 的初始学习率是多少？", "TIDE 的 PSNR 提高了多少分贝？")
_METHOD = "We combine spatial features using an attention module in TIDE."
_SETUP = "We train TIDE with an initial learning rate of 0.005."
_RESULT = "Our TIDE improves PSNR by 2.3 dB over the analytical baseline."
_OTHER = "Further details of the individual trials are presented in the appendix."


def _hit(i, text=_OTHER):
    return {"id": str(i), "score": 1 / i, "text": text,
            "meta": {"chunk_id": str(i), "page_start": i, "page_end": i, "source_path": "paper.md"}}


def _rank(rows, parts):
    pool = QuestionPool("paper.md")
    pool.add("", rows)
    return rank_sentences("".join(_ASK), parts, pool)


def test_a_deep_method_cannot_borrow_a_number_or_lose_its_question_when_shuffled():
    hits = [_hit(i) for i in range(1, 21)]
    hits[0]["text"] = _SETUP + " " + _RESULT
    hits[16]["text"] = _METHOD
    for order in permutations(_ASK):
        q = "".join(order)
        parts = complete_questions(q)
        columns = _rank(hits, parts)
        for ask, sentence, pos in zip(_ASK, (_METHOD, _SETUP, _RESULT), (17, 1, 1)):
            best = columns[ask[:-1]][0]
            assert best.rank == pos
            assert hits[pos-1]["text"][best.span.start:best.span.end] == sentence


@pytest.mark.parametrize("text", [
    _METHOD.replace("TIDE", "TIDE-X"), _METHOD.replace("combine", "may combine"),
    _METHOD.replace("combine", "do not combine"), "Table 5. " + _OTHER,
    _METHOD.replace("attention", "unrelated"), _METHOD[:-1],
    "We train TIDE with a different optimizer. The initial learning rate was not reported.",
    "We train TIDE with an initial learning rate. We take 0.005 as the error tolerance.",
    "We train TIDE with an initial learning rate of 0.005 if pretraining is disabled.",
    "TIDE achieves better PSNR on the final evaluation without retraining.",
])
def test_wrong_subject_qualification_or_missing_detail_cannot_supply_a_direct_answer(text):
    assert not any(_rank([_hit(1, text)], complete_questions("".join(_ASK))).values())


def test_two_questions_one_page_one_original_number():
    text = _METHOD + " " + _SETUP
    inputs = [_hit(1, text), _hit(2, _RESULT), *[_hit(i) for i in range(3, 7)]]
    before = deepcopy(inputs)
    for order in permutations(_ASK):
        q = "".join(order)
        pool = QuestionPool("paper.md")
        pool.add("", inputs)
        admitted = admit_sentences(q, complete_questions(q), pool, inputs, [])
        assert [h["id"] for h in admitted] == [h["id"] for h in inputs]
        rendered = prepare_local_passages(admitted, q, [], [])
        assert _extract_readable_evidence_sentence(rendered[0]).rstrip(".") == text.rstrip(".")
        assert inputs == before


def test_deep_answer_takes_a_spare_slot_once_without_rewriting_source():
    q = "".join(_ASK)
    rows = [_hit(i) for i in range(1, 16)] + [_hit(16, _METHOD)]
    pool = QuestionPool("paper.md")
    pool.add("", rows)
    admitted = admit_sentences(q, complete_questions(q), pool, rows[:6], [])
    assert len(admitted) == 6
    assert admitted[:4] == rows[:4]
    assert [h["id"] for h in admitted].count("16") == 1
    extra = next(h for h in admitted if h["id"] == "16")
    assert extra["text"] == _METHOD and extra["score"] == 1 / 16
    assert "_page_span" not in rows[-1]


def test_only_one_unanswered_question_gets_an_extra_search(monkeypatch, tmp_path):
    from kb.agent import question_candidates as qc

    background = "The TIDE attention module and spatial features are discussed in the appendix."
    hits = [_hit(1, _RESULT), _hit(2, _SETUP), _hit(3), _hit(4), _hit(5, background), _hit(6, _SETUP)]
    original = deepcopy(hits)
    calls = []

    def search(q, retriever, limit, *args, **kwargs):
        calls.append(q)
        return [_hit(8, _METHOD)], [1 / 8], q, False, []

    monkeypatch.setattr(qc, "search_hits_with_fallback", search)
    for order in permutations(_ASK):
        calls.clear()
        result = qc.merge_question_candidates("".join(order), hits, None, tmp_path, 6, [], window=hits)
        assert calls == [_ASK[0]]
        assert result[:4] == hits[:4] and len(result) == 6
        assert result[4]["text"] == _METHOD and result[5] == hits[5]
        assert hits == original


def test_closed_slots_and_already_ranked_answers_cost_no_extra_search():
    q = "".join(_ASK)
    parts = complete_questions(q)

    def unexpected(_):
        pytest.fail("unexpected search")

    for tail in [(_SETUP, _RESULT), (_OTHER, _OTHER)]:
        hits = [_hit(i) for i in range(1, 5)] + [_hit(5, tail[0]), _hit(6, tail[1])]
        pool = QuestionPool("paper.md")
        pool.add("", hits if tail[0] == _SETUP else hits + [_hit(7, _SETUP), _hit(8, _RESULT), _hit(9, _METHOD)])
        admit_sentences(q, parts, pool, hits, [], lookup=unexpected)


def test_failed_deferred_lookup_keeps_previously_ranked_proposal():
    q = "".join(_ASK)
    hits = [_hit(i) for i in range(1, 7)]
    pool = QuestionPool("paper.md")
    pool.add("", hits + [_hit(7, _SETUP)])
    called = []

    def fail(part):
        called.append(part.text)
        raise TimeoutError()

    assert admit_sentences(q, complete_questions(q), pool, hits, [], lookup=fail) == admit_sentences(
        q, complete_questions(q), pool, hits, [],
    )
    assert called == [_ASK[0][:-1]]


def test_bound_numbers_have_priority_over_an_unrelated_relative_gain():
    from kb.agent.question_admission import _reserved_measurement
    from kb.evidence_excerpt_cues import Cue

    def cue(score, value):
        return Cue(score, frozenset(), 0, False, False, value=value)

    row = [cue(2, False)]
    text = "The other configuration leads to a 4.15% increase."
    assert _reserved_measurement(1, text, [[cue(2, True)], row])
    assert _reserved_measurement(1, text, [[cue(8, False)], row])
    assert _reserved_measurement(1, text + " It requires 25 ms.", [[cue(8, True)], row])
    assert not _reserved_measurement(1, text, [[cue(8, True)], row])
