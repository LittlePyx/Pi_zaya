"""Moving one saved candidate into view must not manufacture a new citation."""
from __future__ import annotations

from copy import deepcopy

import pytest

from kb.agent.tools import _extract_readable_evidence_sentence, _fallback_grounded_answer
from kb.multi_evidence_retrieval import complementary_excerpts


_QUERY = "How large was the dataset? Which evaluation metrics were used?"
_ZH = "这个数据集有多大？使用了哪些评估指标？"
_ROWS = (
    "The dataset consists of 16,421 observations collected in the first study.",
    "Evaluation metrics are detailed in the appendix.",
    "Dataset statistics are summarized in the next section.",
    "Additional details of the metrics are discussed below.",
    "An introduction to this research area follows.",
    "We report precision and recall for both systems at each threshold.",
)


def _hits(rows=_ROWS):
    return [{"id": str(i), "score": 0.1, "text": text, "meta": {
        "source_path": "Study.md", "chunk_id": str(i), "page_start": i, "page_end": i,
        "evidence_ready": True, "local_evidence_excerpt": text,
    }} for i, text in enumerate(rows, 1)]


def _display(hits, query=_QUERY, *, full=False, render=_extract_readable_evidence_sentence):
    return complementary_excerpts(query, hits, list(enumerate(hits[:4], 1)), full_library=full, render_preview=render)


@pytest.mark.parametrize("query", [_QUERY, _ZH])
def test_one_real_statement_can_replace_a_redundant_excerpt_with_its_own_page_and_number(query):
    hits = _hits()
    unchanged = deepcopy(hits)
    assert [i for i, _ in _display(hits, query, render=None)] == [1, 2, 3, 4]
    selected = _display(hits, query)
    ids = [i for i, _ in selected]
    assert ids[:2] == [1, 2] and len(set(ids)) == 4 and 6 in ids and 5 not in ids
    assert all(h is hits[i - 1] for i, h in selected)
    answer = _fallback_grounded_answer(query, hits, agent_notes={"research_run": {"query_scope": "current_paper"}})
    assert answer.count("\n- ") == 4 and "16,421" in answer
    assert "precision and recall for both systems at each threshold [6]" in answer
    assert ("第 6 页" if query == _ZH else "page 6") in answer
    assert hits == unchanged


def test_a_complete_description_of_the_authors_action_needs_an_actual_question_term():
    query = "How is the signal assembled? What are the filtering criteria?"
    rows = [
        "The signal is assembled using a calibrated field grid.",
        "Filtering criteria are specific to each group of signals.",
        "The filtering criteria are briefly outlined here.",
        "An introduction to the filtering task follows.",
        "We use two filtering criteria based on curvature and noise.",
        "We use this procedure to produce results in our study.",
    ]
    assert [i for i, _ in _display(_hits(rows), query)] == [1, 2, 3, 5]
    rows[4] = "We plan to use two filtering criteria in future work."
    assert [i for i, _ in _display(_hits(rows), query)] == [1, 2, 3, 4]


@pytest.mark.parametrize("extra", [
    {"local_phrase_match": True}, {"structured_kind": "table_row"}, {"local_table_row": True},
    {"evidence_ready": False}, {"source_path": "Different.md"}, {"source_path": ""},
    {"local_excerpt_joined": True}, {"local_companion_of": 3}, {"page_end": 7},
    {"citation_plan_evidence_quote": _ROWS[-1]}, {"excerpt_right_clipped": True},
    {"excerpt_left_clipped": True}, {"local_evidence_excerpt": "We report precision and recall for the wrong study."},
])
def test_ineligible_fixed_or_unbound_evidence_cannot_initiate_a_swap(extra):
    hits = _hits()
    hits[-1]["meta"].update(extra)
    assert [i for i, _ in _display(hits)] == [i for i, _ in _display(hits, render=None)]


def test_the_only_eligible_later_candidate_keeps_its_original_number():
    hits = _hits()
    hits[4]["meta"]["excerpt_left_clipped"] = True
    assert 6 in [i for i, _ in _display(hits)]
    hits[3]["meta"]["excerpt_left_clipped"] = True
    assert [i for i, _ in _display(hits)] == [1, 2, 3, 4]


def test_no_hidden_statement_or_cross_sentence_subject_can_move_a_preview():
    other = "An unrelated introduction to earlier studies follows."
    hits = _hits((*_ROWS[:5], other + " " + _ROWS[-1]))
    hits[-1]["meta"]["local_evidence_excerpt"] = other
    assert [i for i, _ in _display(hits)] == [1, 2, 3, 4]
    hits[-1]["meta"]["local_evidence_excerpt"] = hits[-1]["text"]
    assert [i for i, _ in _display(hits, render=lambda h: h["text"])] == [1, 2, 3, 4]
    assert [i for i, _ in _display(hits, render=lambda h: other if h is hits[-1] else h["text"])] == [1, 2, 3, 4]


def test_preserve_multiple_sample_sizes_and_keep_the_full_library_path_unchanged():
    protected = _hits((*_ROWS[:2], "The secondary dataset contains 230 observations.",
                       "The validation split contains 42 samples.", *_ROWS[4:]))
    assert [i for i, _ in _display(protected)] == [1, 2, 3, 4]
    assert [i for i, _ in _display(_hits(), full=True)] == [1, 2, 3, 4]


def test_a_new_statement_cannot_displace_the_only_mention_of_either_requested_condition():
    query = "Which filtering criteria were used for curvature and noise? Which metrics did they report?"
    rows = [
        "Filtering criteria included the number of edges in the signal.",
        "The evaluation metrics are given in the supplement.",
        "The curvature of the raw signal was also important.",
        "A test for noise is necessary to distinguish these cases.",
        "We report precision and recall across all of the models.",
        "The experimental setup is given in the appendix.",
    ]
    assert [i for i, _ in _display(_hits(rows), query)] == [1, 2, 3, 4]
    rows[0] = "Filtering criteria for noise included the number of edges in the signal."
    assert [i for i, _ in _display(_hits(rows), query)] == [1, 2, 3, 5]


def test_there_is_no_reason_to_swap_for_another_first_person_description_of_the_same_steps():
    query = "Which filtering criteria were used for curvature and noise? How was the grid constructed?"
    rows = [
        "We use filtering criteria for curvature and noise to measure signal loss.",
        "We constructed the grid using the simplest available method.",
        "The graph traces the entire vertex set.",
        "Data are always collected in sequence.",
        "We use filtering criteria for curvature across all of the models.",
        "The experimental setup is given in the appendix.",
    ]
    assert [i for i, _ in _display(_hits(rows), query)] == [1, 2, 3, 4]


@pytest.mark.parametrize("first,last", [(0, 4), (2, 4), (3, 5)])
def test_clipped_text_on_both_sides_preserves_order_even_when_another_slot_could_move(first, last):
    hits = _hits()
    if last == 5:
        hits[4], hits[5] = hits[5], hits[4]
    hits[first]["meta"]["excerpt_right_clipped"] = True
    hits[last]["meta"]["excerpt_left_clipped"] = True
    assert [slot for slot, _ in _display(hits)] == [1, 2, 3, 4]


_USE_QUERY = "Did they apply any thresholds? Do they use the median variant of smoothing?"
_DIMENSION_QUERY = "Which dimensionality is used for the descriptor? What dataset was used?"


def test_a_repeated_indefinite_word_does_not_displace_the_authors_method():
    rows = [
        "Smoothing has been proposed for image processing.",
        "The smoothing algorithm is applicable to any image.",
        "Large blocks are less suitable for smoothing in general.",
        "Resource usage at any given moment varies with the processor.",
        "In this work we focus on the median filter with reflection padding.",
        "Existing filters are explained in the literature.",
    ]
    hits = _hits(rows)
    saved = deepcopy(hits)
    answer = _fallback_grounded_answer(_USE_QUERY, hits)
    assert "median filter with reflection padding [5]" in answer
    assert "Resource usage" not in answer
    assert hits == saved and answer.count("\n- ") == 4


@pytest.mark.parametrize("neighbor, keep", [
    ("We explored descriptors with dimensions between 16 and 384.", True),
    ("These descriptors do not apply to small objects.", True),
    ("We examined the descriptors in a separate experiment.", False),
    ("We tested the camera with 200 sample frames.", False),
])
def test_method_replacement_checks_the_existing_qualifier_but_does_not_score_it(neighbor, keep):
    from kb.agent.paragraph_context import retain_context
    rows = [
        "We evaluate the descriptor with several transformations.",
        "All data are drawn from the Alpine survey.",
        "The descriptor dimensionality depends on the number of categories.",
        "The descriptor dimensionality varies across tasks.",
        "The reference dataset is available to researchers.",
        "The final descriptor dimensionality is set to 256.",
    ]
    hits = _hits(rows)
    hits[3]["text"] += " " + neighbor
    original = retain_context(_DIMENSION_QUERY, hits)
    answer = _fallback_grounded_answer(_DIMENSION_QUERY, original)
    assert ("[4]." in answer) == keep
    assert ("[3]." in answer) != keep
    assert "is set to 256 [6]" in answer and "Alpine survey [2]" in answer
    if keep:
        assert neighbor[:-1] in answer
    assert answer.count("\n- ") == 4


@pytest.mark.parametrize("question, sentence, matches", [
    (_USE_QUERY, "We use a median smoother for alignment.", True),
    (_USE_QUERY, "We focus on the median variant.", True),
    (_USE_QUERY, "We use a moving average rather than the median.", False),
    (_USE_QUERY, "We use a kernel compared with a median smoother.", False),
    (_USE_QUERY, "We do not use the median variant.", False),
    (_USE_QUERY, "We plan to use the median variant.", False),
    (_USE_QUERY, "We use a filter, but the median is computed separately.", False),
    (_DIMENSION_QUERY, "The descriptor dimensionality was fixed at 128.", True),
    (_DIMENSION_QUERY, "The descriptor dimensionality is equal to the number of clusters, which is 72.", True),
    (_DIMENSION_QUERY, "In past work the descriptor dimensionality was 512.", False),
    (_DIMENSION_QUERY, "The descriptor is different, but output dimensionality is 32.", False),
    (_DIMENSION_QUERY, "The descriptor dimensionality is measured with an input size of 8.", False),
    (_DIMENSION_QUERY, "The descriptor dimensionality was not 25.", False),
    ("本研究采用了哪种中值滤波方法？训练数据集是什么？", "我们采用中值滤波来稳定各个独立传感器的输出。", True),
    ("描述向量的维度是多少？使用什么数据集？", "最终描述向量维度为256。", True),
    ("描述向量的维度是多少？使用什么数据集？", "描述向量的维度与原始数据有关，实验一共做了256次。", False),
])
def test_direct_declaration_bonus_requires_a_subject_in_the_relevant_clause(question, sentence, matches):
    from kb.evidence_method_display import _declaration, distinctive_terms, question_parts

    part = question_parts(question)[int(question == _USE_QUERY)]
    terms = distinctive_terms(part.text) & distinctive_terms(sentence)
    assert bool(_declaration(part, terms, sentence)) == matches
