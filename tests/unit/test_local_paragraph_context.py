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
