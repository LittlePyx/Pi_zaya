"""Protect the original evidence while recovering a second answer within its source block."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.agent.printed_references import mark_printed_numbers
from kb.agent.question_continuations import retain_single_answers
from kb.agent.tools import _extract_readable_evidence_sentence
from kb.excerpt_boundaries import ELLIPSIS, displayed_excerpt

_METHOD = "NOVA 如何融合空间特征？"
_SETUP = "训练 NOVA 的步数、批量大小和学习率分别是多少？"
_RESULTS = "作者使用哪三项指标评估图像质量和感知相似度？"
_SCORES = "加入 ALPHA 模块后，J、F 得分分别达到多少？"
_CHANNEL = "作者在哪个颜色空间的哪个通道上计算峰值信噪比和结构相似度？"
_ANCHOR = "We use an attention module to fuse spatial features in NOVA."
_TRAINING = "We train NOVA for 40k steps with a batch size of 32 and a learning rate of 0.001."
_METRICS = "We evaluate image quality using PSNR [21], SSIM [24] and the perceptual metric LPIPS [29]."
_PAIR = "We compute PSNR and SSIM on the Y channel in the YCbCr color space."
_SCORED = "The ALPHA module improves the J score to 0.67 and the F score to 0.89."
_BACKGROUND = "The experimental protocol is described in the appendix."
_OTHER = "Each scene was captured from three different angles."


def _hits(*sentences, anchor=_ANCHOR):
    return [{"text": value, "score": 1 / n, "meta": {
        "source_path": "source.md", "chunk_id": f"c{n}", "page_start": n, "page_end": n,
        "local_evidence_excerpt": anchor if n == 1 else value,
    }} for n, value in enumerate((" ".join(sentences), _BACKGROUND, _OTHER, "We follow the published protocol."), 1)]


def _review(hits, order=(_METHOD, _SETUP, _RESULTS)):
    before = deepcopy(hits)
    result = retain_single_answers("".join(order), hits)
    assert before == hits
    assert len(result) == len(hits)
    for old, new in zip(hits, result):
        assert (old["text"], old["score"]) == (new["text"], new["score"])
        for key in ("source_path", "chunk_id", "page_start", "page_end"):
            assert old["meta"].get(key) == new["meta"].get(key)
    return result


@pytest.mark.parametrize("reverse", [False, True])
def test_adds_two_distinct_answers_in_source_order_without_displacing_existing_evidence(reverse):
    sequence = (_TRAINING, _ANCHOR) if reverse else (_ANCHOR, _TRAINING)
    hits = _hits(*sequence)
    hits[2]["text"] += " " + _METRICS
    for order in permutations((_METHOD, _SETUP, _RESULTS)):
        result = _review(hits, order)
        shown = mark_printed_numbers(result)
        for index, expected in ((0, " ".join(sequence)), (2, _OTHER + " " + _METRICS)):
            meta = result[index]["meta"]
            assert displayed_excerpt(meta["local_evidence_excerpt"], meta) == expected
            assert _extract_readable_evidence_sentence(shown[index]) == expected.rstrip(".")
        assert result[1::2] == hits[1::2]
        assert _review(result, order) == result


def test_elision_keeps_literal_offsets_and_omits_only_whole_intervening_sentences():
    hits = _hits(_ANCHOR, _OTHER, _BACKGROUND, _METRICS)
    first = _review(hits)[0]
    meta = first["meta"]
    assert meta["local_evidence_excerpt"] == hits[0]["text"]
    assert meta["local_excerpt_gaps"] == [[len(_ANCHOR), first["text"].index(_METRICS)]]
    expected = _ANCHOR + ELLIPSIS + _METRICS
    assert displayed_excerpt(first["text"], meta) == expected
    assert _extract_readable_evidence_sentence(mark_printed_numbers([first])[0]) == expected.rstrip(".")


def test_an_answer_hidden_by_an_existing_elision_can_still_be_recovered_from_another_chunk():
    hits = _hits(_ANCHOR, _TRAINING)
    raw = " ".join((_OTHER, _TRAINING, _BACKGROUND))
    hits[2]["text"] = raw
    hits[2]["meta"].update(local_evidence_excerpt=raw, local_excerpt_joined=True,
                           local_excerpt_gaps=[[len(_OTHER), raw.index(_BACKGROUND)]])
    result = _review(hits)
    assert result[2] == hits[2]
    assert _TRAINING.rstrip(".") in _extract_readable_evidence_sentence(result[0])


@pytest.mark.parametrize("question,answer", [(_CHANNEL, _PAIR), (_SCORES, _SCORED)])
def test_matching_metric_and_score_labels_are_required_in_the_answer_itself(question, answer):
    hit = _review(_hits(_ANCHOR, answer), (_METHOD, _SETUP, question))[0]
    assert _extract_readable_evidence_sentence(hit) == (_ANCHOR + " " + answer).rstrip(".")


@pytest.mark.parametrize("question,wrong", [
    (_SETUP, _TRAINING.replace("NOVA", "ORBIT")),
    (_SETUP, _TRAINING.replace("NOVA", "NOVA-XL")),
    (_SETUP, _TRAINING.replace("steps", "epochs")),
    (_SETUP, _TRAINING.replace("steps", "iterations")),
    (_SETUP, _TRAINING.replace("40k steps", "several steps")),
    (_SETUP, _TRAINING.replace("We train", "We do not train")),
    (_SCORES, _SCORED.replace("ALPHA", "BETA")),
    (_SCORES, _SCORED.replace("F score", "K score")),
    (_CHANNEL, _PAIR.replace("SSIM", "LPIPS")),
    (_RESULTS, _METRICS.replace("SSIM", "PSNR")),
    (_RESULTS, _METRICS.replace("SSIM", "MAE, SSIM")),
])
def test_other_subjects_units_or_metric_counts_do_not_answer_the_question(question, wrong):
    hits = _hits(_ANCHOR, wrong)
    assert _review(hits, (_METHOD, question, "稀疏注意力机制的原理是什么？")) == hits


@pytest.mark.parametrize("lead", [
    "We train ORBIT instead of NOVA on eight machines.",
    "We train ORBIT to replace NOVA on eight machines.",
    "We do not train NOVA on the local machines.",
])
def test_a_passive_statement_cannot_inherit_a_replaced_or_negated_subject(lead):
    passive = _TRAINING.replace("We train NOVA", "The model is trained")
    hits = _hits(lead, passive, anchor=lead)
    assert _review(hits) == hits


def test_passive_training_statement_can_continue_a_named_subject():
    passive = _TRAINING.replace("We train NOVA", "The model is trained")
    hits = _hits(_ANCHOR, passive)
    assert _extract_readable_evidence_sentence(_review(hits)[0]) == hits[0]["text"].rstrip(".")


@pytest.mark.parametrize("metadata", [
    {"page_end": 2}, {"page_start": None}, {"chunk_id": ""}, {"source_path": "other.md"},
    {"excerpt_left_clipped": True}, {"excerpt_right_clipped": True}, {"evidence_ready": False},
    {"local_excerpt_sentence": 1}, {"local_table_row": True}, {"citation_plan_evidence_quote": _ANCHOR},
])
def test_keeps_fixed_clipped_unbound_or_cross_page_excerpts(metadata):
    hits = _hits(_ANCHOR, _TRAINING)
    hits[0]["meta"].update(metadata)
    assert _review(hits) == hits


@pytest.mark.parametrize("intervening", [
    "However, these results exclude the difficult cases.",
    "The authors withdrew the earlier measurements and revised the training process.",
    "<!-- kb_page: 2 -->", "\n## Training\n", "| Batch | Steps |", _ANCHOR, _TRAINING,
])
def test_no_join_across_restrictions_structural_boundaries_or_repeated_text(intervening):
    hits = _hits(_ANCHOR, intervening, _TRAINING)
    assert _review(hits) == hits


def test_ambiguous_answers_and_already_visible_answers_leave_each_card_unchanged():
    hits = _hits(_ANCHOR, _TRAINING)
    hits[1]["text"] += " " + _TRAINING.replace("40k", "50k")
    assert _review(hits) == hits
    hits[1]["text"] = hits[1]["meta"]["local_evidence_excerpt"] = _TRAINING
    assert _review(hits) == hits


def test_scope_and_fixed_lookups_are_untouched():
    hits = _hits(_ANCHOR, _TRAINING)
    assert _review(hits, (_METHOD, _SETUP)) == hits
    assert _review(hits, ("请给出原文，" + _METHOD, _SETUP, _RESULTS)) == hits
    hits[-1]["meta"]["local_table_row"] = True
    assert _review(hits) == hits


@pytest.mark.parametrize("question,unit", [
    ("训练 NOVA 时设置了多少轮？", "epochs"),
    ("训练 NOVA 时共迭代了多少次？", "iterations"),
])
def test_matching_training_unit_and_number_are_visible(question, unit):
    answer = _TRAINING.replace("40k steps", "42 " + unit)
    hits = _hits(_ANCHOR, answer)
    result = _review(hits, (_METHOD, question, _RESULTS))
    assert _extract_readable_evidence_sentence(result[0]) == hits[0]["text"].rstrip(".")


@pytest.mark.parametrize("score", [0, -1, None, "1.0"])
def test_requires_a_positive_numeric_source_score(score):
    hits = _hits(_ANCHOR, _TRAINING)
    hits[0]["score"] = score
    assert _review(hits) == hits
