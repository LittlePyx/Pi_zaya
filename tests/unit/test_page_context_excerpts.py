"""Each side of a page break keeps its own original text, citation and physical page."""
from __future__ import annotations

from copy import deepcopy

import pytest

from api.local_evidence_render import build_local_evidence_system_a_plan, render_local_excerpts
from kb.agent.companion_passages import companion_passages, visible_companions
from kb.agent.tools import _fallback_grounded_answer
from kb.evidence_precision import cited_passage

_QUERY = "How are the online data used? Which stations undergo secondary offline filtering?"
_HEAD = ("We use the online data for initial localization. "
         "We perform secondary offline filtering on the coastal stations with the aim of")
_CONTEXT = ("removing reflections near the U.S. shoreline. "
            "Since these reflections affect localization, offline filtering is only applied after the survey.")
_REPEAT = "Localization is also discussed in the appendix."


def _hit(key, page, quote, text=None):
    return {"text": text or quote, "id": str(key), "score": 10 - key, "meta": {
        "source_path": "stations.md", "page_start": page, "page_end": page, "chunk_id": str(key),
        "heading_path": "Processing", "local_evidence_excerpt": quote,
    }}


def _rows():
    rows = [
        _hit(1, 8, _HEAD), _hit(2, 3, "The measurements were collected in summer."),
        _hit(3, 9, _REPEAT, _CONTEXT + " " + _REPEAT),
    ]
    rows[0]["meta"]["local_excerpt_joined"] = True
    return rows


def test_two_page_context_keeps_independent_literal_citations_and_visible_condition():
    hits = _rows()
    old = deepcopy(hits)
    packed = companion_passages(_QUERY, hits)
    assert hits == old
    assert [cited_passage(h) for h in packed] == [_HEAD, hits[1]["text"], _CONTEXT]
    assert [h["id"] for h in packed] == ["1", "2", "3"]
    answer = _fallback_grounded_answer(_QUERY, packed)
    assert _HEAD + "… [1]" in answer and "…" + _CONTEXT.rstrip(".") + " [3]" in answer
    assert answer.index("[1]") < answer.index("[3]") < answer.index("[2]")
    numbered, plan, paths = build_local_evidence_system_a_plan(packed)
    rec = {"id": 8, "role": "assistant", "content": answer, "meta": {
        "local_evidence_only": True, "refs_user_msg_id": 7, "canonical_hit_paths": paths,
        "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
    }}
    render_local_excerpts(rec, {"hits": numbered, "prompt": _QUERY}, 8, 7, "en", {"id": 7, "role": "user", "content": _QUERY})
    cards = rec["meta"]["paper_guide_contracts"]["render_packet"]["cite_details"]
    anchors = {c["reader_evidence_quote"]: c["anchor"] for c in cards}
    assert anchors[_HEAD] != anchors[_CONTEXT]


@pytest.mark.parametrize("change", [
    "other_page", "different_source", "duplicate", "section", "code", "measured", "locked", "no_referent",
    "no_condition", "other_claim", "multi_page", "unavailable", "not_at_edge", "same_chunk", "glossary", "table",
])
def test_never_claim_an_unrelated_page_is_a_continuation(change):
    hits = _rows()
    other = hits[2]["meta"]
    if change == "other_page":
        other.update(page_start=10, page_end=10)
    elif change == "different_source":
        other["source_path"] = "other/stations.md"
    elif change == "duplicate":
        hits.append(_hit(4, 9, _REPEAT, hits[2]["text"]))
    elif change == "section":
        other.update(heading_path="Supplement")
    elif change == "code":
        hits[2]["text"] = "~~~\n" + hits[2]["text"] + "\n~~~"
    elif change == "measured":
        quote = "Secondary offline filtering was used at 12 stations."
        hits[2] = _hit(3, 9, quote, _CONTEXT + " " + quote)
    elif change == "locked":
        other["citation_plan_evidence_quote"] = _REPEAT
    elif change == "no_referent":
        hits[2]["text"] = hits[2]["text"].replace("these reflections", "these uncertainties")
    elif change == "no_condition":
        hits[2]["text"] = hits[2]["text"].replace("only ", "")
    elif change == "other_claim":
        hits[2]["text"] = hits[2]["text"].replace("offline filtering", "variance estimation")
    elif change == "multi_page":
        other["page_end"] = 10
    elif change == "unavailable":
        other["evidence_ready"] = False
    elif change == "not_at_edge":
        hits[0]["text"] += " correcting regional deviations."
    elif change == "same_chunk":
        other["chunk_id"] = "1"
    elif change == "glossary":
        other["local_phrase_match"] = True
    elif change == "table":
        other["structured_kind"] = "table"
    assert companion_passages(_QUERY, hits)[2] == hits[2]


def test_untrusted_order_hint_cannot_cross_a_source_or_add_a_hidden_slot():
    hits = _rows()
    hits[0]["meta"]["excerpt_right_clipped"] = True
    hits[2]["meta"].update(local_page_context_of=1, excerpt_left_clipped=True, source_path="other.md")
    for size in (2, 3):
        selected = list(enumerate(hits[:size], 1))
        assert visible_companions(_QUERY, hits, selected) == selected
