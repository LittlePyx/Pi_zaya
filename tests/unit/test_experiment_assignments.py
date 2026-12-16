"""An abbreviation or nearby number does not by itself identify the intended experiment."""
from __future__ import annotations

from copy import deepcopy

import pytest

from kb.evidence_fields import (
    complete_settings, detail_bonus, group_entry, repeated_assignment, requested_fields, requests_groups,
)
from kb.evidence_phase_assignments import phase_columns
from kb.evidence_priorities import regional_scores
from kb.evidence_questions import question_parts
from kb.evidence_source_focus import PaperPostings, _source_scores

_QUERY = "Compare Polar batch size in fine-tuning and pretraining. Which datasets were compared?"
_FIRST = "For fine-tuning, we use a batch size of 24 before calibration."
_SECOND = "We use a batch size of 96 observations per sensor with randomized order"
_TAIL = f"2.1 Pre-training settings\nWe initialize the encoder. {_SECOND}"


def _row(text, n=1, **meta):
    return {"text": text, "id": str(n), "meta": {
        "source_path": "coast.md", "page_start": 2, "page_end": 2, "chunk_id": str(n), **meta,
    }}


def _columns(rows, *, prompt=_QUERY, sources=None):
    before = deepcopy(rows)
    result = phase_columns(question_parts(prompt), rows, [[20 - i, 0] for i in range(len(rows))],
                           [sources or {"coast.md": 8}, {}])
    assert rows == before
    return result


def test_exact_same_page_tail_prefers_the_full_parameter_sentence():
    rows = [_row(_FIRST), _row(_TAIL, 2), _row(_SECOND + " in each epoch.", 3)]
    assert _columns(rows) == [(0, [0, 0, 18])]
    assert not _columns(rows, sources={"coast.md": 8, "other.md": 8})
    assert not _columns(rows, prompt=_QUERY.replace("batch size", "batch size and momentum"))
    assert not _columns(rows, prompt=_QUERY.replace("Compare", "Describe"))
    assert not _columns([*rows[:2], _row(rows[2]["text"].replace("96", "64"), 3)])


@pytest.mark.parametrize("meta", [
    {"source_path": "inland.md"}, {"page_start": 1, "page_end": 1}, {"page_end": 3},
    {"structured_kind": "table"}, {"evidence_ready": False}, {"heading_path": "Bibliography"},
])
def test_heading_must_belong_to_the_same_usable_source_page(meta):
    assert not _columns([_row(_FIRST), _row(_TAIL, 2, **meta), _row(_SECOND + " per epoch.", 3)])


@pytest.mark.parametrize("separator", ["\n\n", "\n2.2 Results\n", "\nFine-tuning\n", "\n<!-- kb_page: 4 -->\n"])
def test_another_section_or_page_stops_the_inherited_phase(separator):
    text = f"3. Pretraining\nWe initialize the model.{separator}{_SECOND} per batch."
    assert not _columns([_row(_FIRST), _row(text, 2)])


def test_two_direct_assignments_can_compete_without_headings():
    other = "We use a batch size of 21 for pretraining."
    assert _columns([_row(_FIRST), _row(other, 2)]) == [(0, [0, 19])]
    assert not _columns([_row(_FIRST), _row(other.replace("pretraining", "fine-tuning"), 2)])
    assert not _columns([_row(_FIRST + " " + other), _row(other, 2)])
    assert not _columns([_row(_FIRST), _row(other.replace("batch size", "strain"), 2)])


def test_repetition_requires_attribution_same_stage_value_and_units():
    part = question_parts(_QUERY)[0]
    old = "Following prior work, we use a batch size of 24 images for fine-tuning on land."
    new = "We use the batch size 24 images for fine-tuning on land."
    assert repeated_assignment(part, old, new)
    assert not repeated_assignment(part, new, old)
    for a, b in [("24", "-24"), ("24", "24.5"), ("images", "patches"),
                 ("fine-tuning", "pretraining"), ("We use", "We do not use")]:
        assert not repeated_assignment(part, old, new.replace(a, b))


def test_named_section_and_coordinated_schedule_remain_specific():
    phase = question_parts("How does Polar warm up and decay? Which datasets are compared?")[0]
    common = frozenset({"warmup", "decay"})
    joint = "We use exponential warmup and decay."
    independent = "We use exponential warmup and set weight decay to 0.02."
    assert detail_bonus(phase, common, joint) > detail_bonus(phase, common, independent)
    inventory = question_parts(_QUERY)[1]
    entry = "Settings follow the Ridge Dataset. Valley Dataset. We collected monthly observations."
    assert requests_groups(inventory) and group_entry(entry)
    assert not group_entry("Results on Ridge Dataset and Valley Dataset.")
    assert not group_entry("We assessed both sets. Ridge Dataset. We used the Ridge Dataset.")
    assert not requests_groups(question_parts(_QUERY.replace("Which datasets", "Which scores"))[1])


def test_training_setup_cannot_lend_a_value_to_another_field():
    part = question_parts("What momentum and weight decay are used? What is the size of the control?")[0]
    fields = requested_fields(part)
    pair = "We use momentum of 0.82 and weight decay of 0.03."
    assert complete_settings(fields, pair)
    assert not complete_settings(fields, "We use momentum of 0.82 and weight decay is discussed elsewhere.")
    assert not complete_settings(fields, "We do not use momentum of 0.82 and weight decay of 0.03.")
    texts = ["We discuss settings. " + pair, "4.1 Experimental setup\nOur protocol is fixed. " + pair,
             pair + "\n4.1 Experimental setup\nWe repeat the experiment."]
    values = regional_scores([part], [_row(t, i) for i, t in enumerate(texts)], [{}])
    assert values[1][0] > max(values[0][0], values[2][0])


def test_a_repeated_label_does_not_establish_both_sampling_categories():
    part = question_parts("How are negative labels randomly generated? How many records are used?")[0]
    common = frozenset({"random", "negative"})
    both = "We randomly assign 80% labelled as True and 20% labelled as False."
    assert detail_bonus(part, common, both) > detail_bonus(part, common, both.replace("False", "True"))


def test_two_distant_prefixes_do_not_rival_an_introduction_or_repeated_title_phrase():
    rows = [_row(text, source_path=name) for name, text in (
        ("weak", "Terminal data from satellite mapping. Terminal data from satellite mapping."),
        ("once", "Terrain mapping on the coast. This was useful."),
        ("owner", "Terrain mapping on the coast\nWe survey terrain mapping in dry weather."),
        ("claim", "A new technique called TerMap is used here."),
    )]
    papers = PaperPostings(rows)
    part = question_parts("How does TerMap correct drift? What is the sampling interval?")[0]
    weights, = _source_scores([part], papers.openings)
    assert weights["weak"] < weights["once"] < weights["owner"] < weights["claim"]
    assert papers.by_name["ter-map"].count("owner") == 1


def test_separate_answers_from_one_work_keep_the_lead_and_do_not_remove_other_sources():
    from kb.evidence_priorities import reorder

    parts = question_parts("How does Polar detect drift? Which sensors are used? How is the frequency selected?")
    assert len(parts) == 3
    rows = [_row(f"Test item {n}.", n, source_path="later.md" if n < 2 else "coast.md") for n in range(6)]
    scores = [[5, 0, 6], [6, 3, 2], [0, 12, 0], [14, 0, 0], [1, 0, 1], [0, 0, 11]]
    original = list(range(len(rows)))
    support = [{"later.md": 1, "coast.md": 9}, {}, {}]
    assert reorder(parts, rows, scores, original, 6, {}, hints=support) == [0, 2, 3, 5, 1, 4]
    assert reorder(parts, rows, scores, original, 6, {}, hints=[{}, {}, {}]) == original
    assert reorder(parts, rows, scores, original, 6, {"later.md": (0, 2)}, hints=support) == original
    assert original == list(range(6))


def test_complete_settings_are_not_exchanged_for_another_papers_parameter_list():
    from kb.agent.tools import _fallback_grounded_answer

    question = "What momentum and weight decay were used training Polar? What batch size and weight decay are used by Orchid?"
    rows = [
        _row("The training loss depends on the weight decay and the batch size.", 1, source_path="third.md"),
        _row("We use a batch size of 72 and weight decay of 0.08.", 2, source_path="orchid.md"),
        _row("We use a weight decay of 0.001 and a momentum of 0.87.", 3),
        _row("For Polar, the training schedule depends on the initial weight decay.", 4, source_path="third.md"),
        _row("The loss is a function of momentum and weight decay in training.", 5, source_path="third.md"),
        _row("Orchid batch size 72 weight decay 0.08 optimizer momentum 0.81 0.91 training epochs 25 40.",
             6, source_path="orchid.md"),
    ]
    for row in rows:
        row["meta"]["local_evidence_excerpt"] = row["text"]
    result = _fallback_grounded_answer(question, rows, agent_notes={"research_run": {"query_scope": "library"}})
    assert "[2]" in result and "[3]" in result and "0.87" in result and "72" in result


def test_list_in_one_statement_requires_each_name_on_the_same_source_page():
    from kb.evidence_fields import group_list
    from kb.evidence_page_spans import rank_page_spans

    parts = question_parts(_QUERY)
    hints = [{}, {"coast.md": 6}]
    quote = "The Valley Dataset was smaller than both Ridge and Coast."
    entry = _row("Ridge Dataset2. We sampled the valley. Coast Dataset. We measured rainfall.")
    assert group_list(quote) == {"Valley", "Ridge", "Coast"}
    assert not group_list("We compared MRR and ROC. The Valley Dataset is small.")
    assert not group_list("The Valley Dataset was used by Ridge and Coast models.")
    row = _row("The groups are listed below. " + quote, 2)

    def rank(other, target=row):
        return rank_page_spans(parts, [other, target], [[0., 0.], [0., 1.]], hints)

    span = rank(entry)[1]
    assert row["text"][span.start:span.end] == quote
    assert not rank(_row(entry["text"].replace("Coast", "Brook")))
    assert not rank(_row(entry["text"], source_path="lake.md"))
    assert not rank(_row(entry["text"], page_start=3, page_end=3))
    assert not rank(_row(entry["text"], evidence_ready=False))
    assert not rank(entry, _row(quote[:-1]))
    assert not rank(entry, _row("The Valley Dataset was evaluated using MRR and ROC."))
    assert not rank(entry, _row(quote, structured_kind="table"))
