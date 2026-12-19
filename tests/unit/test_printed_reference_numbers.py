"""The number printed inside an excerpt must survive without creating a new source."""
from __future__ import annotations

from copy import deepcopy

import pytest

from api.chat_render import enrich_messages_with_reference_render
from api.local_evidence_render import build_local_evidence_system_a_plan
from kb.agent import tools, verify_answer_citations
from kb.agent.printed_references import mark_printed_numbers, verification_text

QUESTION = "Which datasets were used? How long did training take?"
SENTENCE = "We used the Lake [2] and Grove [41, 52–54] datasets for evaluation."
SECOND = "Training lasted 72 hours using the same hardware."


def _hits():
    return [{"text": t, "id": str(i), "meta": {
        "source_path": "same.md", "page_start": i, "page_end": i, "local_evidence_excerpt": t,
    }} for i, t in enumerate((SENTENCE, SECOND), 1)]


def _packet(hits, content, *, packet_only=True):
    numbered, plan, paths = build_local_evidence_system_a_plan(hits)
    row = {"id": 14, "role": "assistant", "content": content, "meta": {
        "local_evidence_only": True, "refs_user_msg_id": 13, "canonical_hit_paths": paths,
        "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
    }}
    saved = deepcopy((numbered, row))
    record, = enrich_messages_with_reference_render(
        [row], {13: {"hits": numbered}}, conv_id="session", render_packet_only=packet_only,
    )
    assert (numbered, row) == saved
    return record["meta"]["paper_guide_contracts"]["render_packet"]


@pytest.mark.parametrize("packet_only", [False, True])
def test_printed_numbers_have_no_click_target_and_do_not_affect_verification(packet_only):
    before = _hits()
    rows = mark_printed_numbers(before)
    assert before == _hits()
    legacy = tools._fallback_grounded_answer(QUESTION, before)
    content = tools._fallback_grounded_answer(QUESTION, rows)
    assert SENTENCE.rstrip(".") in content
    assert SENTENCE.rstrip(".") not in legacy
    assert " ".join(verification_text(content, rows).split()) == " ".join(legacy.split())
    claims = verify_answer_citations(content, rows).claims
    assert any(r.get("bound_citation_numbers") == [1] and "Lake" in r["text"] for r in claims)
    assert all(not r.get("unresolved_citation_numbers") for r in claims)
    for hits, answer in ((before, legacy), (rows, content)):
        packet = _packet(hits, answer, packet_only=packet_only)
        cards = packet["cite_details"]
        assert [(c["page_start"], c["num"]) for c in cards] == [(1, 1), (2, 1)]
        assert cards[0]["reader_evidence_quote"] == SENTENCE
        assert packet["rendered_body"].count("](#kb-cite-local-") == 2
        if hits is rows:
            for field in ("rendered_body", "rendered_content", "copy_markdown", "copy_text"):
                assert SENTENCE.rstrip(".") in packet[field]


def test_edits_cannot_be_excused_as_printed_references():
    rows = mark_printed_numbers(_hits())
    answer = tools._fallback_grounded_answer(QUESTION, rows)
    changed = answer.replace("Lake [2]", "Lake [91]")
    assert "[91]" in verification_text(changed, rows)
    assert [r["page_start"] for r in _packet(rows, changed)["cite_details"]] == [2]
    rows[0]["text"] = SENTENCE.replace("Grove", "Hill")
    assert verification_text(answer, rows) == answer
    assert [r["page_start"] for r in _packet(rows, answer)["cite_details"]] == [2]


@pytest.mark.parametrize("updates", [
    {"page_end": 2}, {"evidence_ready": False}, {"local_evidence_excerpt": "Different [2] source."},
    {"citation_plan_evidence_quote": SENTENCE}, {"local_table_row": True}, {"source_path": ""},
])
def test_stale_unlocated_and_structured_excerpts_do_not_opt_in(updates):
    hit = _hits()[0]
    hit["meta"].update(updates)
    assert not mark_printed_numbers([hit])[0]["meta"].get("local_printed_numbers")


def test_printed_numbers_cannot_smuggle_a_markdown_link():
    row = _hits()[0]
    row["text"] = row["meta"]["local_evidence_excerpt"] = "We used a [2](#kb-cite-fake) identifier."
    assert not mark_printed_numbers([row])[0]["meta"].get("local_printed_numbers")


def test_replay_detects_swapped_occurrences_and_missing_text():
    from tools.research_qa.audit_compound_links import validate_links
    from tools.research_qa.visible_evidence_control import LocalTurn

    rows = mark_printed_numbers(_hits())
    packet = _packet(rows, tools._fallback_grounded_answer(QUESTION, rows))
    turn = LocalTurn(rows, {0: SENTENCE.rstrip("."), 1: SECOND.rstrip(".")})
    validate_links(turn, packet)
    with pytest.raises(ValueError, match="changed"):
        validate_links(turn, {**packet, "rendered_body": packet["rendered_body"].replace("Lake [2]", "Lake")})
    first, second = packet["cite_details"]
    first["anchor"], second["anchor"] = second["anchor"], first["anchor"]
    with pytest.raises(ValueError, match="changed"):
        validate_links(turn, packet)
    first["anchor"] = second["anchor"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_links(turn, packet)


def test_printed_numbers_before_another_parenthetical_citation_remain_bound():
    rows = _hits()
    text = "We used Lake [33] (and Hill [19]) to evaluate each model."
    rows[0]["text"] = rows[0]["meta"]["local_evidence_excerpt"] = text
    marked = mark_printed_numbers(rows)
    answer = tools._fallback_grounded_answer(QUESTION, marked)
    packet = _packet(marked, answer)
    assert text.rstrip(".") in packet["rendered_body"]
    assert [c["page_start"] for c in packet["cite_details"]] == [1, 2]
    for suffix in ("(and Hill [19])", " (https://example.org)", " (and link/path [19])", " (and Hill [19](url))"):
        rows[0]["text"] = rows[0]["meta"]["local_evidence_excerpt"] = "Use Lake [33]" + suffix + "."
        assert not mark_printed_numbers(rows)[0]["meta"].get("local_printed_numbers")
