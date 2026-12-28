"""Decide four visible citations from complete, actually rendered answers."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.agent.question_display import allocate_displays
from kb.agent.tools import _extract_readable_evidence_sentence, _fallback_grounded_answer

_QUESTIONS = ("NOVA 如何使用注意力模块融合空间特征？", "训练 NOVA 的初始学习率是多少？", "NOVA 的 PSNR 提高了多少分贝？")
_METHOD = "We use an attention module to fuse spatial features in NOVA."
_SETUP = "We train NOVA with an initial learning rate of 0.001."
_RESULT = "Our NOVA improves the PSNR over the baseline by 2.6 dB."
_LEAD = "The following paragraphs summarize the main findings."
_BACKGROUND = "Additional details are reported in the appendix."
_OTHER = "The reader can consult the supplementary material."


def _hits(*sentences):
    return [{"text": s, "score": 1.0 / i, "meta": {
        "source_path": "paper.md", "page_start": i, "page_end": i, "chunk_id": f"c{i}",
        "local_evidence_excerpt": s,
    }} for i, s in enumerate(sentences, 1)]


def _allocate(hits, order=_QUESTIONS, indices=(1, 2, 3, 4)):
    selected = [(i, hits[i - 1]) for i in indices]
    before = deepcopy((hits, selected))
    result = allocate_displays("".join(order), hits, selected, _extract_readable_evidence_sentence)
    assert before == (hits, selected)
    assert all(hit is hits[i - 1] for i, hit in result)
    assert len(result) == len(indices)
    return [i for i, hit in result]


def test_two_new_answers_fit_together_and_keep_original_citation_numbers():
    hits = _hits(_BACKGROUND, _RESULT, _OTHER, _LEAD, _METHOD, _SETUP)
    for order in permutations(_QUESTIONS):
        indices = _allocate(hits, order, (4, 2, 1, 3))
        assert indices[:2] == [4, 2]
        assert set(indices[2:]) == {5, 6}
    response = _fallback_grounded_answer(
        "".join(_QUESTIONS), hits, agent_notes={"research_run": {"query_scope": "current_paper"}},
    )
    for i, sentence in ((2, _RESULT), (5, _METHOD), (6, _SETUP)):
        line, = [s for s in response.splitlines() if s.endswith(f"[{i}].")]
        assert f"第 {i} 页" in line and sentence.rstrip(".") in line


@pytest.mark.parametrize("elide", [False, True])
def test_does_not_miss_the_last_rendered_sentence_of_a_joined_excerpt(elide):
    excerpt = _METHOD + (" " + _OTHER + " " if elide else " ") + _SETUP
    hits = _hits(_LEAD, _RESULT, _METHOD, _BACKGROUND, excerpt)
    meta = hits[-1]["meta"]
    meta["local_excerpt_joined"] = True
    if elide:
        meta["local_excerpt_gaps"] = [[len(_METHOD), excerpt.index(_SETUP)]]
    # The renderer drops the final stop but preserves the first one.
    expected = _METHOD + (" […] " if elide else " ") + _SETUP.rstrip(".")
    assert _extract_readable_evidence_sentence(hits[-1]) == expected
    assert _allocate(hits) == [1, 2, 3, 5]


def test_a_sentence_inside_the_elision_does_not_count_as_displayed():
    excerpt = " ".join((_METHOD, _SETUP, _OTHER))
    hits = _hits(_LEAD, _RESULT, _METHOD, _BACKGROUND, excerpt)
    hits[-1]["meta"].update(local_excerpt_joined=True, local_excerpt_gaps=[[len(_METHOD), excerpt.index(_OTHER)]])
    assert _extract_readable_evidence_sentence(hits[-1]) == _METHOD + " […] " + _OTHER.rstrip(".")
    assert _allocate(hits) == [1, 2, 3, 4]


def test_one_slot_favors_a_joint_answer_over_a_single_setting():
    hits = _hits(_LEAD, _RESULT, "However, these data exclude low light.", _OTHER,
                 _SETUP, _METHOD + " " + _SETUP)
    hits[-1]["meta"]["local_excerpt_joined"] = True
    for order in permutations(_QUESTIONS):
        assert _allocate(hits, order) == [1, 2, 3, 6]


def test_stable_tie_break_uses_chunk_identity_and_never_adds_a_redundant_answer():
    hits = _hits(_LEAD, _METHOD, _RESULT, _BACKGROUND, _SETUP, _SETUP)
    hits[4]["meta"]["chunk_id"] = "z"
    hits[5]["meta"]["chunk_id"] = "a"
    assert _allocate(hits) == [1, 2, 3, 6]
    assert _allocate(hits, indices=(1, 2, 3, 5)) == [1, 2, 3, 5]


@pytest.mark.parametrize("protected", [
    "Our measured gain exceeded 12 dB on held-out patches.",
    "However, the procedure failed under low light.",
])
def test_no_room_when_lead_answers_and_qualifications_are_all_needed(protected):
    assert _allocate(_hits(_LEAD, _METHOD, _RESULT, protected, _SETUP)) == [1, 2, 3, 4]


@pytest.mark.parametrize("source,visible", [
    (_BACKGROUND, _METHOD),
    (_METHOD + " " + _BACKGROUND, _BACKGROUND),
    (_METHOD, _METHOD.replace("NOVA", "ORBIT")),
    (_METHOD, "We reject the following claim: " + _METHOD),
    (_METHOD.rstrip("."), _METHOD.rstrip(".")),
])
def test_both_source_and_visible_preview_must_contain_the_same_answer(source, visible):
    hits = _hits(_LEAD, _SETUP, _RESULT, _OTHER, source)
    hits[-1]["meta"]["local_evidence_excerpt"] = visible
    assert _allocate(hits) == [1, 2, 3, 4]


@pytest.mark.parametrize("preceding", [
    "We never train NOVA under these conditions.",
    "We train ORBIT in place of NOVA for the next evaluation.",
])
def test_an_unnamed_setting_cannot_inherit_a_negated_or_replaced_subject(preceding):
    setup = _SETUP.replace(" NOVA", "")
    hits = _hits(_LEAD, _METHOD, _RESULT, _OTHER, preceding + " " + setup)
    hits[-1]["meta"]["local_evidence_excerpt"] = setup
    assert _allocate(hits) == [1, 2, 3, 4]


@pytest.mark.parametrize("metadata", [
    {"excerpt_left_clipped": True}, {"excerpt_right_clipped": True}, {"local_table_row": True},
    {"source_path": "other.md"}, {"page_end": 9}, {"evidence_ready": False},
    {"citation_plan_evidence_quote": _METHOD},
])
def test_no_new_slot_for_a_clipped_fixed_or_out_of_scope_candidate(metadata):
    hits = _hits(_LEAD, _SETUP, _RESULT, _BACKGROUND, _METHOD)
    hits[-1]["meta"].update(metadata)
    assert _allocate(hits) == [1, 2, 3, 4]


def test_no_allocation_in_ordered_prompts_or_when_a_table_is_selected():
    hits = _hits(_LEAD, _SETUP, _RESULT, _BACKGROUND, _METHOD)
    assert _allocate(hits, ("按顺序" + _QUESTIONS[0], *_QUESTIONS[1:])) == [1, 2, 3, 4]
    assert _allocate(hits, indices=(1, 2, 3)) == [1, 2, 3]
    hits[3]["meta"]["local_table_row"] = True
    assert _allocate(hits) == [1, 2, 3, 4]


def test_same_page_companion_can_yield_only_its_own_slot_for_complete_coverage():
    hits = _hits(_RESULT, _SETUP, _OTHER, _BACKGROUND, _METHOD)
    hits[0]["text"] = _RESULT + " " + _BACKGROUND
    hits[3] = deepcopy(hits[0])
    hits[3]["meta"].update(local_companion_of=1, local_evidence_excerpt=_BACKGROUND)
    for order in permutations(_QUESTIONS):
        assert _allocate(hits, order) == [1, 2, 3, 5]
    for change in ({"local_table_row": True}, {"page_start": 9, "page_end": 9},
                   {"chunk_id": "unverified"}, {"local_companion_of": 7}):
        modified = deepcopy(hits)
        modified[3]["meta"].update(change)
        assert _allocate(modified) == [1, 2, 3, 4]
    hits[1] = _hits(_OTHER)[0]
    assert _allocate(hits) == [1, 2, 3, 4]


def test_unbound_metric_grid_can_yield_only_to_complete_coverage():
    grid = "NOVA PSNR ↑ SSIM ↑ LPIPS ↓ Model Epoch Training set"
    hits = _hits(_LEAD, grid, _METHOD, _RESULT, _SETUP)
    for order in permutations(_QUESTIONS):
        assert set(_allocate(hits, order)) == {1, 3, 4, 5}
    # A concrete measurement keeps the row protected.
    measured = _hits(_LEAD, grid + " 32.7 dB", _METHOD, _RESULT, _SETUP)
    assert _allocate(measured) == [1, 2, 3, 4]
