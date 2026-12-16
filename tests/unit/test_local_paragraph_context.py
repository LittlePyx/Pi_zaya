"""An adjacent condition travels with the quoted source, never with another ranked item."""
from __future__ import annotations

from copy import deepcopy

import pytest

from api.local_evidence_render import _bound_bullet, build_local_evidence_system_a_plan
from kb.agent.paragraph_context import focus_sentence, retain_context, selection_passage
from kb.agent.tools import _extract_readable_evidence_sentence, _format_grounded_evidence_bullet
from kb.evidence_precision import cited_passage
from kb.excerpt_boundaries import MAX_PREVIEW

_QUERY = "How was the measurement made? What effect did the coating have?"
_LEAD = "The measured efficiency was 16.3% higher with the coating."
_LIMIT = "However, this difference was not significant after correction."


def _hit(seed=_LEAD, text=_LEAD + " " + _LIMIT, **meta):
    return {"text": text, "meta": {"source_path": "group/receiver.md", "chunk_id": "p",
                                    "local_evidence_excerpt": seed, **meta}}


@pytest.mark.parametrize("location", [{"page_start": 3, "page_end": 3}, {"block_id": "paragraph-3"}])
def test_verbatim_context_does_not_displace_the_selected_sentence_on_replay(location):
    original = _hit(**location)
    before = deepcopy(original)
    hit, = retain_context(_QUERY, [original])
    quote = original["text"]
    assert selection_passage(hit) == original == before
    assert cited_passage(hit) == quote
    assert _extract_readable_evidence_sentence(hit) == quote.rstrip(".")
    assert focus_sentence(hit, quote) == _LEAD
    assert "local_excerpt_joined" not in hit["meta"]
    assert retain_context(_QUERY, [hit]) == [hit]
    numbered, plan, paths = build_local_evidence_system_a_plan([hit])
    row, slot, path = numbered[0], plan["slots"][0], paths[0]
    assert slot["evidence_quote"] == quote and slot["page_start"] == location.get("page_start")
    bullet = _format_grounded_evidence_bullet(1, row, prefer_zh=False)
    assert _bound_bullet(bullet, 1, row, slot, path)
    assert not _bound_bullet(bullet.replace("not ", ""), 1, row, slot, path)
    assert not _bound_bullet(bullet, 1, row, {**slot, "evidence_quote": _LEAD}, path)


@pytest.mark.parametrize("metadata", [
    {"page_start": 2, "page_end": 3}, {"page_start": 2}, {"page_start": 0, "page_end": 0},
    {"page_start": None, "page_end": None}, {"evidence_ready": False}, {"structured_kind": "table_row"},
    {"local_excerpt_joined": True}, {"local_phrase_match": True}, {"citation_plan_evidence_quote": _LEAD},
    {"local_companion_of": 3}, {"excerpt_left_clipped": True}, {"excerpt_right_clipped": True},
])
def test_a_range_an_unresolved_page_or_a_protected_quote_stays_unchanged(metadata):
    hit = _hit(**metadata)
    assert retain_context(_QUERY, [hit])[0] is hit


@pytest.mark.parametrize("gap", [
    "\n\n", "\n<!-- kb_page: 3 -->\n", "\n# Other experiments\n", "\n| Sensor | Voltage |\n",
    "\n$$\na+b=c\n$$\n", " [13] ", " " + "x" * MAX_PREVIEW + " ",
])
def test_no_elision_across_structured_or_oversized_intervals(gap):
    row = _hit(text=_LEAD + gap + _LIMIT, page_start=3, page_end=3)
    assert retain_context(_QUERY, [row])[0] is row


def test_verbatim_setup_precedes_the_referent_and_invalid_offsets_cannot_inject_a_sentence():
    setup = "The imaging data included 83 independent participants."
    lead = "This subset was evaluated by four adjudicators."
    hit, = retain_context("How was the subset evaluated?", [_hit(lead, setup + "  " + lead)])
    assert hit["meta"]["local_excerpt_sentence"] == 2
    assert cited_passage(hit) == setup + "  " + lead
    for invalid in (None, True, -1, 0, 3, "2", []):
        forged = {**hit, "meta": {**hit["meta"], "local_excerpt_sentence": invalid}}
        assert not focus_sentence(forged, hit["text"])
    assert not focus_sentence({**hit, "text": lead}, hit["text"])
    assert not focus_sentence(hit, setup)


def test_do_not_add_an_unrelated_statement_or_a_second_occurrence():
    hit = _hit(text=_LEAD + " Experiments on satellites are described in the appendix.")
    duplicate = _hit(text=_LEAD + " " + _LIMIT + " " + _LEAD)
    assert retain_context(_QUERY, [hit, duplicate]) == [hit, duplicate]


def test_chinese_negative_qualification_keeps_the_source_order():
    lead = "探测器在所有室温实验中的测量精度均有提高。"
    other = "然而，在低温环境下并未发现相同的差异。"
    hit, = retain_context("探测器的测量精度有何变化？", [_hit(lead, lead + other)])
    assert cited_passage(hit) == lead + other
    assert "并未发现" in _extract_readable_evidence_sentence(hit)


def test_keep_the_actual_count_with_its_short_dataset_explanation():
    lead = "We collected responses using a multilingual questionnaire."
    pointer = "The data are summarized in the supplementary table."
    count = "There were a total of 28,504 responses from five regions."
    extra = "However, this separate pilot exercise ran in another city."
    text = " ".join((lead, pointer, count, extra))
    hit, = retain_context("How many responses did the questionnaire receive?",
                          [_hit(lead, text, page_start=7, page_end=7)])
    passage = cited_passage(hit)
    assert passage == " ".join((lead, pointer, count))
    assert focus_sentence(hit, passage) == lead
    assert "28,504 responses" in _extract_readable_evidence_sentence(hit)
    assert extra not in _extract_readable_evidence_sentence(hit)


def test_keep_a_short_chain_of_referents_without_crossing_into_the_previous_topic():
    topic = "The southern station entered service in spring."
    setup = "A new detector was put into operation."
    pointer = "This instrument was used to test eight specimens."
    result = "These included six with a hard coating."
    hit, = retain_context(_QUERY, [_hit(result, " ".join((topic, setup, pointer, result)))])
    passage = cited_passage(hit)
    assert passage == " ".join((setup, pointer, result))
    assert focus_sentence(hit, passage) == result
    assert selection_passage(hit)["meta"]["local_evidence_excerpt"] == result
    split = _hit(result, setup + "\n\n" + pointer + " " + result)
    assert cited_passage(retain_context(_QUERY, [split])[0]) == pointer + " " + result


def test_numbered_samples_and_hashtags_survive_an_exact_local_quote():
    lead = "The sample #12 contained the token #NorthSea in the original report."
    hit = _hit(lead, lead, page_start=9, page_end=9)
    assert _extract_readable_evidence_sentence(hit) == lead[:-1]
    numbered, plan, paths = build_local_evidence_system_a_plan([hit])
    bullet = _format_grounded_evidence_bullet(1, numbered[0], prefer_zh=False)
    assert "#12" in bullet and "#NorthSea" in bullet
    assert _bound_bullet(bullet, 1, numbered[0], plan["slots"][0], paths[0])
    assert not _bound_bullet(bullet.replace("#12", "#13"), 1, numbered[0], plan["slots"][0], paths[0])


def test_a_sequence_marker_does_not_push_out_the_explanation():
    first = ("The observed variation between independent recordings remained inconclusive "
             "even after we repeated the calibration later that month.")
    lead = "We also compared the sensor readings under the new field conditions."
    explanation = ("Because of the lack of daylight under these conditions, all sensor readings "
                   "were taken under artificial light and checked by two technicians.")
    assert len(first + lead + explanation) > MAX_PREVIEW
    row = _hit(lead, " ".join((first, lead, explanation)))
    (hit,) = retain_context("How were the field recordings compared?", [row])
    assert cited_passage(hit) == lead + " " + explanation


def test_longer_adjacent_bound_and_its_interpretation_use_one_literal_paired_window():
    bound = ("Under the same alignment the relative detector response below 12 mV "
             "excluded the shaded portion of the calibrated range.")
    seed = ("The detector response also shows that signals recorded during the illuminated "
            "interval remain consistent with the calibration, while the readings from the "
            "second interval cannot distinguish between the two possible configurations "
            "within the stated tolerance.")
    prompt = "What does detector response imply about those configurations?"
    quote = bound+" "+seed
    original = _hit(seed, quote, page_start=9, page_end=9)
    hit, = retain_context(prompt, [original])
    assert len(quote) > MAX_PREVIEW and hit["meta"]["local_excerpt_joined"]
    assert cited_passage(hit) == quote
    assert selection_passage(hit) == original
    assert _extract_readable_evidence_sentence(hit) == quote.rstrip(".")
    assert focus_sentence(hit, quote) == seed
    for key in ("local_excerpt_joined", "chunk_id", "page_end"):
        incomplete = deepcopy(hit)
        incomplete["meta"].pop(key)
        assert not focus_sentence(incomplete, quote)
    for first, second, q, page in [
        (bound, seed, prompt, 10),
        (bound, seed.replace("also ", ""), prompt, 9),
        (bound.replace("below 12 mV", "in the dark"), seed, prompt, 9),
        (bound, seed, "What does the configuration imply?", 9),
        (bound, seed.replace("calibration", "calibration of the first detector " * 6), prompt, 9),
    ]:
        row = _hit(second, first+" "+second, page_start=9, page_end=page)
        assert retain_context(q, [row])[0] is row
