"""Other pages are manual reading targets, never additional citations."""
from __future__ import annotations

import hashlib
from copy import deepcopy

import pytest

from api.chat_render import enrich_messages_with_reference_render
from api.local_evidence_render import build_local_evidence_system_a_plan
from kb.agent.tools import _fallback_grounded_answer


def _conversation(*, pages=(1, 2, 3, 4, 5, 6), sources=None, texts=None):
    prompt = "What is the camera resolution? What is the measured wavelength?"
    passages = texts or [
        "The camera resolution was 2200 × 1400.", "We used a stable detector.",
        "The detection frequency was varied slightly.", "This study used a circular mirror.",
        "The measured wavelength was 404 nm.", "We compared two different mirrors.",
    ]
    hits = [{"id": str(i), "text": text, "meta": {
        "source_path": sources[i] if sources else "Camera.md", "local_evidence_excerpt": text,
        "page_start": page, "page_end": page, "evidence_ready": True,
    }} for i, (text, page) in enumerate(zip(passages, pages))]
    numbered, plan, paths = build_local_evidence_system_a_plan(hits)
    refs = {"hits": numbered, "prompt": prompt, "prompt_sig": hashlib.sha1(prompt.encode()).hexdigest()[:16]}
    user = {"id": 18, "role": "user", "content": prompt}
    answer = {"role": "assistant", "id": 19, "content": _fallback_grounded_answer(prompt, hits[:4]), "meta": {
        "local_evidence_only": True, "refs_user_msg_id": 18, "local_evidence_other_pages": [{"slot": 99}],
        "canonical_hit_paths": paths, "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
    }}
    return user, answer, refs


def _render(user, answer, refs, packet_only=True):
    snapshot = deepcopy((user, answer, refs))
    out = enrich_messages_with_reference_render(
        [user, answer], {18: refs}, conv_id="sample", render_packet_only=packet_only,
    )[-1]
    assert (user, answer, refs) == snapshot
    return out


@pytest.mark.parametrize("packet_only", [True, False])
def test_manual_page_links_do_not_change_reviews_anchors_visible_quotes_or_copy(packet_only):
    user, answer, refs = _conversation()
    out = _render(user, answer, refs, packet_only)
    meta = out["meta"]
    packet = meta["paper_guide_contracts"]["render_packet"]
    assert meta["local_evidence_review"][1]["status"] == "missing"
    assert not meta["local_evidence_review"][1]["anchors"]
    assert len(packet["cite_details"]) == 4
    anchor = packet["cite_details"][0]["anchor"]
    assert meta["local_evidence_other_pages"] == [
        {"slot": 5, "page": 5, "source_anchor": anchor}, {"slot": 6, "page": 6, "source_anchor": anchor},
    ]
    assert "404 nm" not in str(packet)
    assert answer["content"] == out["content"]
    updated = _conversation(texts=[h["text"].replace("404 nm", "804 nm") for h in refs["hits"]])
    assert _render(*updated, packet_only)["render_cache_key"] != out["render_cache_key"]


def test_no_duplicate_pages_per_source_and_no_new_paper():
    names = ["A.md", "B.md", "A.md", "B.md", "B.md", "C.md"]
    meta = _render(*_conversation(pages=(1, 2, 3, 4, 1, 5), sources=names))["meta"]
    extra, = meta["local_evidence_other_pages"]
    assert extra["page"] == 1 and extra["slot"] == 5
    assert extra["source_anchor"] == meta["paper_guide_contracts"]["render_packet"]["cite_details"][1]["anchor"]
    pages = _render(*_conversation(pages=(1, 2, 3, 4, 5, 5)))["meta"]["local_evidence_other_pages"]
    assert len(pages) == 1
    assert "local_evidence_other_pages" not in _render(*_conversation(pages=(1, 2, 3, 4, 4, 3)))["meta"]


@pytest.mark.parametrize("case", [
    "body", "condition", "owner", "signature", "source", "slot", "candidate", "edited", "removed", "blocked", "empty",
    "unbound", "stale_numeric",
])
def test_invalid_or_stale_data_cannot_restore_a_cached_navigation_action(case):
    user, answer, refs = _conversation(pages=(1, 2, 3, 4, 5))
    meta = answer["meta"]
    if case == "body":
        refs["hits"][-1]["text"] = "The measured wavelength was 850 nm."
    if case == "condition":
        user["content"] = "Which wavelength is nominal?"
    if case == "owner":
        user["id"] = 17
    if case == "signature":
        del refs["prompt_sig"]
    if case == "source":
        meta["canonical_hit_paths"][-1] = "Other.md"
    if case == "slot":
        meta["answer_quality"]["citation_plan"]["slots"][-1]["page_start"] = 6
    if case == "candidate":
        refs["hits"][-1]["meta"]["ref_answer_citation_num"] = 4
    if case == "edited":
        answer["content"] = answer["content"].replace("2200", "1100")
    if case == "removed":
        refs["hits"].pop()
    if case == "blocked":
        meta["answer_contract"] = {"source_policy_payload": {"uses_local_knowledge_base": False}}
    if case == "unbound":
        refs["prompt"] = ""
        refs["prompt_sig"] = hashlib.sha1(b"").hexdigest()[:16]
    if case == "stale_numeric":
        refs["hits"][-1]["meta"]["page_start"] = 5.0
    if case == "empty":
        meta["answer_quality"]["has_hits"] = False
    assert "local_evidence_other_pages" not in _render(user, answer, refs)["meta"]


@pytest.mark.parametrize("extra", [
    {"page_end": 6}, {"page_start": True, "page_end": True}, {"evidence_ready": False},
    {"local_table_row": True}, {"structured_kind": "equation"}, {"source_path": "Other.md"},
    {"heading_path": "Study / References"}, {"heading_path": "参考文献"}, {"heading_path": "Bibliography"},
])
def test_skip_invalid_candidate_even_with_an_internally_consistent_saved_plan(extra):
    user, answer, refs = _conversation(pages=(1, 2, 3, 4, 5))
    refs["hits"][-1]["meta"].update(extra)
    refs["hits"], plan, paths = build_local_evidence_system_a_plan(refs["hits"])
    answer["meta"]["answer_quality"]["citation_plan"] = plan
    answer["meta"]["canonical_hit_paths"] = paths
    assert "local_evidence_other_pages" not in _render(user, answer, refs)["meta"]
