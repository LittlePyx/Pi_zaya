"""An operation performed in a paper must beat a repeated topic without changing its source."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.agent import question_candidates as qc
from kb.evidence_excerpt_cues import excerpt_cues
from kb.evidence_questions import complete_questions
from kb.question_operation import answers_operation, component_anchor, experiment_context, source_statement

_SAMPLE = "在 Delta 上评估图像时，选择哪些类别，如何从验证集中取样？"
_MECHANISM = "在纹理迁移中，用什么变换减小两个域的差异？"
_BRANCH = "Luma 的空间分支如何编码特征图，引导信息来自哪里？"
_SIZE = "训练 Vega 时裁剪图像区域多大，每批有多少个样本？"
_TASKS = [_SAMPLE, _MECHANISM, _BRANCH]
_ANSWER = "For Delta, we use a random validation image from each of the first 30 classes."
_CROP = "We crop images to 192 × 192 and use a batch size of 12."
_BRANCH_TEXT = "We introduce a spatial branch to encode each feature map under the guidance of depth information."
_ANCHOR = "Our proposed Luma network includes a spectral branch and a spatial branch."


def _part(query):
    others = [t for t in _TASKS if t != query]
    return complete_questions(query + "".join(others[:2]))[0]


def _row(i, text):
    return {"id": str(i), "text": text, "score": 0.3, "meta": {
        "source_path": "paper.md", "page_start": 4, "page_end": 4, "chunk_id": str(i),
    }}


def test_explicit_sampling_beats_keyword_background_in_all_orders(monkeypatch, tmp_path):
    background = "The Delta validation image dataset includes several broad categories of validation images."
    hits = [_row(i, "Here we give an outline of the remaining sections.") for i in range(6)]
    hits[0] = _row(0, background)
    hits[-1] = _row(5, "We report a gain of 2.5 dB over the previous method.")
    fresh = _row("new", _ANSWER)
    before = deepcopy([hits, fresh])
    part = _part(_SAMPLE)
    assert qc._strength(excerpt_cues([part], background)[0]) >= qc._strength(excerpt_cues([part], _ANSWER)[0])

    def lookup(p, *args):
        return [(fresh, _ANSWER)] if p == part else []

    monkeypatch.setattr(qc, "_passages", lookup)
    for order in permutations(_TASKS):
        merged = qc.merge_question_candidates("".join(order), hits, None, tmp_path, 6, [])
        assert merged[:4] == hits[:4] and merged[5] == hits[5]
        span = merged[4]["_page_span"]
        assert merged[4]["text"][span.start:span.end] == _ANSWER
    assert [hits, fresh] == before


@pytest.mark.parametrize("quote", [
    _ANSWER.replace("we use", "we might use"), _ANSWER.replace("we use", "we do not use"),
    _ANSWER.replace("we use", "previous authors use"), _ANSWER.replace("validation", "training"),
    _ANSWER.replace("30 classes", "30 trials"), _ANSWER.replace("random", "random baseline"),
])
def test_do_not_reserve_uncertain_or_incomplete_sampling(quote):
    part = _part(_SAMPLE)
    assert not (source_statement(quote, quote) and answers_operation(part, excerpt_cues([part], quote)[0], quote))


def test_subject_context_requires_a_specific_implementation_and_matching_title():
    part = _part(_SIZE)
    context = "Implementation Details. We train with an adaptive optimizer. " + _CROP
    assert experiment_context(part, _CROP, context, "Vega: Learning image reconstruction")
    assert not experiment_context(part, _CROP, context, "Vega-X: Learning image reconstruction")
    assert not experiment_context(part, _CROP, _CROP, "Vega: Learning image reconstruction")
    assert not experiment_context(part, _CROP, context.replace("We train", "We train OrionNet"), "Vega: Example")


def test_branch_requires_explicit_named_membership():
    part = _part(_BRANCH)
    assert component_anchor(part, _BRANCH_TEXT, ["Background.", _ANCHOR]) == 1
    for phrase in ("Luma-X", "Another", "previous Luma"):
        assert component_anchor(part, _BRANCH_TEXT, [_ANCHOR.replace("Luma", phrase)]) is None
    assert component_anchor(part, _BRANCH_TEXT, [_ANCHOR.replace("spatial", "temporal")]) is None


@pytest.mark.parametrize("duplicate", [False, True])
def test_bound_setting_survives_competing_sampling(monkeypatch, tmp_path, duplicate):
    size = "Vega 训练时的批量大小是多少？"
    value = "We train Vega with a batch size of 64 images."
    topic = "The Delta validation image dataset includes several broad categories of validation images."
    passages = [
        topic, "This section is organized as follows.", "An overview of the architecture follows.",
        "We evaluate related work elsewhere.", "This paragraph is followed by an appendix.",
        "We obtain an improvement of 2.2 dB over the baseline.",
    ]
    if duplicate:
        passages[4] = passages[2]
    hits = [_row(i, text) for i, text in enumerate(passages)]
    for i in (2, 4):
        hits[i]["meta"]["local_evidence_excerpt"] = passages[i]
    mapping = {size: (_row("batch", value), value), _SAMPLE: (_row("sample", _ANSWER), _ANSWER)}

    def lookup(p, *args):
        q = p.text + "？"
        return [mapping[q]] if q in mapping else []

    monkeypatch.setattr(qc, "_passages", lookup)
    merged = qc.merge_question_candidates(_SAMPLE + size + _MECHANISM, hits, None, tmp_path, 6, [])
    ids = [h["id"] for h in merged]
    assert "batch" in ids and ids[-1] == "5"
    assert ("sample" in ids) == duplicate


def test_direct_operation_can_replace_only_unrequested_background():
    from kb.question_display_coverage import reserve_question_displays

    snippets = [
        "We discuss validation images in Delta and their processing.",
        "The reported gain over previous methods is 0.14 dB.",
        "The average processing rate is 35 frames per second.",
        "Our experiments suggest that this strategy may generalize to new scenes.",
        _ANSWER,
    ]
    hits = [_row(i, text) for i, text in enumerate(snippets)]
    selected = list(enumerate(hits[:4], 1))
    for order in permutations(_TASKS):
        out = reserve_question_displays("".join(order), hits, selected, lambda h: h["text"])
        assert [i for i, _ in out] == [1, 2, 3, 5]
    for important in [
        "The results suggest that the error may drop by 12 percent.",
        "We cannot confirm a gain, although the report suggests that this may help.",
    ]:
        hits[3]["text"] = important
        out = reserve_question_displays("".join(_TASKS), hits, selected, lambda h: h["text"])
        assert out == selected


def test_do_not_trade_a_requested_dataset_count_for_batch_settings():
    from kb.question_display_coverage import _incidental

    part = _part(_SIZE)
    count = "The training dataset contains 1600 samples."
    assert _incidental(count, part, [part])
    dataset = _part("训练集有多少张图像？")
    assert not _incidental(count, part, [part, dataset])
    assert not _incidental(count + " We use a batch size of 16.", part, [part])
