"""A literal answer can displace a repetition, never another question's only evidence."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.agent.companion_passages import companion_passages, visible_companions
from kb.chinese_answer_slots import answer_slots, reserve_answer
from kb.evidence_method_display import prefer_visible_method

_QUESTIONS = ("训练使用什么优化器和学习率？", "实验使用哪款 GPU？", "光谱图像如何重建？")
_QUERY = "".join(_QUESTIONS)
_DEVICE = "All experiments were conducted on a single T400 GPU with 16 GB of memory."
_CONFIG = "The learning rate is set to 0.004 with the AdamW optimizer."


def _hit(n, sentence, tail=""):
    return {"text": (sentence + " " + tail).strip(), "score": 0.2, "meta": {
        "source_path": "experiment.md", "chunk_id": f"section-{n}", "page_start": n, "page_end": n,
        "local_evidence_excerpt": sentence,
    }}


def _rows():
    return [_hit(1, _CONFIG, _DEVICE), _hit(2, "Spectral image reconstruction uses sparse coding."),
            *[_hit(i, "General information about this work is presented below.") for i in range(3, 7)]]


@pytest.mark.parametrize("bad", [
    "We did not use the T400 GPU for the experiments.",
    "We ran this experiment on a T400 CPU.",
    "Figure 8. Experiments conducted on the T400 GPU.",
    "We use the T400 processor for testing. GPU support follows later.",
    "We conducted the tests on a GPU.",
    "We used the T400 GPU to train the network",
    "We conducted tests <!-- kb_page: 3 --> on the T400 GPU.",
])
def test_device_requires_an_occupied_role_in_one_complete_sentence(bad):
    slot = next(s for s in answer_slots(_QUERY) if "GPU" in s.text)
    assert slot.matches(_DEVICE) and not slot.matches(bad)


def test_disjoint_answers_can_share_a_chunk_without_increasing_the_budget():
    for clauses in permutations(_QUESTIONS):
        query = "".join(clauses)
        rows = _rows()
        before = deepcopy(rows)
        result = companion_passages(query, rows, current_paper=True)
        assert len(result) == len(rows) and rows == before and result[:2] == rows[:2]
        extra, = [h for h in result if h["meta"].get("local_companion_of")]
        assert extra["text"] == rows[0]["text"]
        assert extra["meta"]["local_evidence_excerpt"] == _DEVICE
        assert extra["meta"]["chunk_id"] == "section-1" and extra["meta"]["page_start"] == 1
        shown = visible_companions(query, result, list(enumerate(result[:4], 1)), current_paper=True)
        assert len(shown) == 4 and {1, 2, result.index(extra) + 1} <= {i for i, _ in shown}


def test_no_reassignment_for_other_scopes_or_fixed_targets():
    rows = _rows()
    assert companion_passages(_QUERY, rows, full_library=True) == rows
    assert companion_passages(_QUERY, rows) == rows
    for key in ("local_table_row", "local_phrase_match", "citation_plan_evidence_quote", "structured_kind"):
        pinned = deepcopy(rows)
        pinned[-1]["meta"][key] = "fixed"
        assert companion_passages(_QUERY, pinned, current_paper=True) == pinned
    assert not answer_slots("依次回答" + _QUERY)


def test_one_missing_answer_cannot_evict_a_leader_or_a_method():
    rows = _rows() + [_hit(7, _DEVICE)]
    rows[0] = _hit(1, _CONFIG)
    before = deepcopy(rows)
    values = [[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10], [0, 0, 0], [1, 0, 0], [0, 1, 1]]
    order = list(range(7))
    spans = reserve_answer(_QUERY, rows, order, 6, values, {4})
    assert order == [0, 1, 2, 3, 4, 6, 5] and rows == before
    assert rows[6]["text"][slice(*spans[6])] == _DEVICE
    # Another, conflicting literal is not an unambiguous answer.
    rows.append(_hit(8, _DEVICE.replace("T400", "T500")))
    order = list(range(8))
    assert not reserve_answer(_QUERY, rows, order, 6, values + [[0, 1, 1]], set())
    assert order == list(range(8))


def test_display_uses_both_fields_without_assuming_an_initial_rate():
    rows = _rows()
    rows[0], rows[4] = _hit(1, _DEVICE), _hit(5, _CONFIG)
    chosen = list(enumerate(rows[:4], 1))
    shown = prefer_visible_method(_QUERY, rows, chosen, lambda hit: hit["text"])
    assert len(shown) == 4 and {1, 2, 5} <= {i for i, _ in shown}
    slot = next(s for s in answer_slots(_QUERY.replace("学习率", "初始学习率")) if "优化器" in s.text)
    assert not slot.matches(_CONFIG)
    assert not slot.matches("The initial learning rate is set to 0.003 without the Adam optimizer.")


def test_inherited_subject_cannot_be_replaced_by_another_named_model():
    query = "Alpha 的模型用什么架构？训练使用什么优化器和学习率？Zeta 的模型如何评价？"
    config = next(s for s in answer_slots(query) if "优化器" in s.text)
    wrong = "Zeta was trained with the AdamW optimizer and a learning rate of 0.004."
    assert config.part.context == ("alpha",)
    assert not config.matches(wrong)
    assert config.matches(wrong.replace("Zeta", "Alpha"))
    rows = _rows()
    rows[0] = _hit(1, "Alpha uses a sequence of convolutional blocks.", wrong)
    assert companion_passages(query, rows, current_paper=True) == rows
    rows[0] = _hit(1, "Alpha uses a sequence of convolutional blocks.")
    rows.append(_hit(7, wrong))
    order = list(range(7))
    assert not reserve_answer(query, rows, order, 6, [[0, 0, 0]] * 7, set())
    assert order == list(range(7))


@pytest.mark.parametrize("sentence", [
    "We conducted all GPU experiments using 16 GB of host memory.",
    "We used a GPU to train the A256 model with 16 GB of memory.",
    "We trained on an A100 CPU while reporting the GPU results separately.",
])
def test_device_model_must_describe_the_requested_processor(sentence):
    slot = next(s for s in answer_slots(_QUERY) if "GPU" in s.text)
    assert not slot.matches(sentence)
    assert slot.matches("We used an NVIDIA 4090 GPU to run the experiment.")


def test_an_evaluation_action_alone_does_not_answer_why():
    query = "网络使用哪两种先验？训练批量是多少？在 Atlas-3D 上为什么只采用第二个评估条件？"
    slot = next(s for s in answer_slots(query) if "Atlas" in s.text)
    action = "We use Atlas-3D to evaluate the model as a baseline."
    assert not slot.matches(action)
    assert slot.matches("We use Atlas-3D because the evaluation requires a clean depth image.")
    rows = _rows()
    rows[0] = _hit(1, "The training batch size is set to 32.", action)
    assert companion_passages(query, rows, current_paper=True) == rows