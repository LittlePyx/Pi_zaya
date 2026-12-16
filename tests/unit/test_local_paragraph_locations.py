from __future__ import annotations

from copy import deepcopy
import hashlib
import os

import pytest

from api.chat_render import enrich_messages_with_reference_render
from api.local_evidence_render import build_local_evidence_system_a_plan
from kb.agent.tools import _fallback_grounded_answer
from kb.chunking import chunk_markdown
from kb.source_blocks import load_source_blocks


_QUOTE = "Computed recall changed in the second series of experiments."
_PARAGRAPH = "We repeated the comparison. " + _QUOTE + " The difference was significant only at low power."
_PREFIX = "Two groups of detectors were used for the experiment.\n\n"


def _case(tmp_path, monkeypatch):
    path = tmp_path / "Observations.md"
    body = _PREFIX + _PARAGRAPH
    path.write_text(body, encoding="utf-8")
    monkeypatch.setenv("KB_MD_DIR", str(tmp_path))
    monkeypatch.setattr("api.deps.load_prefs", lambda: {})
    chunks = chunk_markdown(body, str(path))
    assert len(chunks) == 1 and "page_start" not in chunks[0]["meta"]
    hit = chunks[0]
    hit["meta"].update(chunk_id="observation/1", local_evidence_excerpt=_QUOTE)
    prompt = "How did the recall change?"
    numbered, plan, paths = build_local_evidence_system_a_plan([hit])
    user = {"role": "user", "id": 17, "content": prompt}
    reply = {"role": "assistant", "id": 18, "content": _fallback_grounded_answer(prompt, numbered), "meta": {
        "local_evidence_only": True, "refs_user_msg_id": 17, "canonical_hit_paths": paths,
        "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
    }}
    refs = {"hits": numbered, "prompt": prompt, "prompt_sig": hashlib.sha1(prompt.encode()).hexdigest()[:16]}
    return path, user, reply, refs


def _packet(user, reply, refs, *, only=False):
    before = deepcopy((user, reply, refs))
    result = enrich_messages_with_reference_render([reply] if only else [user, reply], {17: refs},
                                                    conv_id="test", render_packet_only=only)[-1]
    assert before == (user, reply, refs)
    return result["meta"]["paper_guide_contracts"]["render_packet"]


def test_unique_unpaginated_paragraph_can_be_opened_without_guessing_a_page(tmp_path, monkeypatch):
    path, user, reply, refs = _case(tmp_path, monkeypatch)
    plan = reply["meta"]["answer_quality"]["citation_plan"]
    slot, = plan["slots"]
    original, identified = load_source_blocks(path)
    assert original["block_id"] != identified["block_id"]
    assert slot["block_id"] == identified["block_id"] and slot["anchor_id"] == identified["anchor_id"]
    assert slot["page_start"] is None and slot["page_end"] is None
    assert slot["paragraph_sha256"] == hashlib.sha256(_PARAGRAPH.encode()).hexdigest()
    assert "anchor_id" not in refs["hits"][0]["meta"]
    packet = _packet(user, reply, refs)
    assert packet == _packet(user, reply, refs, only=True)
    card, = packet["cite_details"]
    assert card["routing_reason"] == "local_evidence_paragraph"
    assert card["evidence_fingerprint"] == slot["paragraph_sha256"]
    assert not card["page_start"] and not card["page_end"]
    assert card["anchor_id"] == slot["anchor_id"] and card["block_id"] == slot["block_id"]
    assert card["evidence_quote"] == card["reader_evidence_quote"] == _QUOTE
    assert card["anchor"] in packet["rendered_body"] and "significant" not in packet["rendered_body"]


@pytest.mark.parametrize("change", [
    "stale", "moved", "duplicate", "qualifier", "abridged", "heading", "marker", "split", "removed", "outside",
    "body", "unsigned", "prompt", "previous", "owner", "digest", "source", "unready", "legacy", "unknown_page",
    "slot_index", "ref_index",
])
def test_unpaginated_turn_does_not_guess_after_an_edit_or_rebind_an_old_slot(tmp_path, monkeypatch, change):
    path, user, reply, refs = _case(tmp_path, monkeypatch)
    assert len(_packet(user, reply, refs)["cite_details"]) == 1
    slot = reply["meta"]["answer_quality"]["citation_plan"]["slots"][0]
    hit = refs["hits"][0]
    text = path.read_text(encoding="utf-8")
    if change == "stale":
        path.write_text(text.replace("second", "fourth"), encoding="utf-8")
    elif change == "moved":
        path.write_text(_PREFIX + text, encoding="utf-8")
    elif change == "duplicate":
        path.write_text(text + "\n\n" + _QUOTE, encoding="utf-8")
    elif change == "qualifier":
        before = path.stat()
        path.write_text(text.replace("low", "max"), encoding="utf-8")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert before.st_size == path.stat().st_size
    elif change == "abridged":
        hit["text"] = _QUOTE
    elif change == "heading":
        path.write_text("# Results\n\n" + text, encoding="utf-8")
    elif change == "marker":
        path.write_text(text + "\n\n<!-- kb_page: 1 -->\n", encoding="utf-8")
    elif change == "split":
        path.write_text(text.replace(" The difference", "\n\nThe difference"), encoding="utf-8")
    elif change == "removed":
        path.unlink()
    elif change == "outside":
        monkeypatch.setenv("KB_MD_DIR", str(tmp_path / "other"))
    elif change == "body":
        reply["content"] = reply["content"].replace("second", "sixth")
    elif change == "unsigned":
        refs.pop("prompt_sig")
    elif change == "prompt":
        refs["prompt_sig"] = "a" * 16
    elif change == "previous":
        user["content"] = "Different question"
    elif change == "owner":
        reply["meta"].pop("refs_user_msg_id")
    elif change == "digest":
        slot["paragraph_sha256"] = "0" * 64
    elif change == "source":
        reply["meta"]["canonical_hit_paths"] = [str(path.with_name("other.md"))]
    elif change == "unready":
        hit["meta"]["evidence_ready"] = False
    elif change == "legacy":
        slot.pop("paragraph_sha256")
        slot.update(block_id="", anchor_id="", anchor_kind="")
    elif change == "slot_index":
        slot["candidate_hits"] = [True]
    elif change == "ref_index":
        hit["meta"]["ref_answer_citation_num"] = 1.0
    elif change == "unknown_page":
        hit["meta"].update(page_start=None, page_end=None)
    packet = _packet(user, reply, refs)
    assert not packet["cite_details"] and "#kb-cite-local-" not in packet["rendered_body"]


@pytest.mark.parametrize("text", [
    "Figure 2: " + _PARAGRAPH, "Table 4. " + _PARAGRAPH, "| " + _PARAGRAPH + " |",
    "Conditions & power & " + _PARAGRAPH, "- " + _PARAGRAPH, "### " + _PARAGRAPH,
    "This is a longer passage. " + _PARAGRAPH, _PARAGRAPH + " " + _QUOTE,
    "\x60\x60\x60\n" + _PARAGRAPH + "\n\x60\x60\x60",
])
def test_non_prose_or_incomplete_saved_passage_does_not_receive_an_anchor(tmp_path, monkeypatch, text):
    path, _, _, refs = _case(tmp_path, monkeypatch)
    path.write_text(text, encoding="utf-8")
    hit = refs["hits"][0]
    hit["text"] = _PARAGRAPH if text.startswith("This is") else text
    slot, = build_local_evidence_system_a_plan([hit])[1]["slots"]
    assert not slot["block_id"] and not slot.get("paragraph_sha256")
