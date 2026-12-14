from __future__ import annotations

import hashlib
from copy import deepcopy

import pytest

from api.chat_render import enrich_messages_with_reference_render
from api.local_evidence_render import build_local_evidence_system_a_plan
from kb.agent.tools import _fallback_grounded_answer
from kb.visible_evidence_review import VisibleExcerpt, review_visible_excerpts


def _review(question, *excerpts):
    return review_visible_excerpts(question, [VisibleExcerpt(f"a{i}", t) for i, t in enumerate(excerpts)])


def test_only_visible_phrases_values_and_units_contribute():
    q = "What was the detector latency? What was the sample frequency? What wavelength was used?"
    rows = _review(q, "The detector latency was 31 ms.", "The sample frequency is in Figure 8 [31].",
                   "The independent instrument ran at 60 Hz.")
    assert [r["status"] for r in rows] == ["matched", "partial", "missing"]
    assert [r["anchors"] for r in rows] == [["a0"], ["a1"], []]
    assert rows[1]["reason"] == "value"
    assert _review(q, "The detector latency estimate was 20 kHz.")[0]["reason"] == "unit"
    assert _review(q, "The measured detector latency was recorded. […] The sensor ran for 10 ms.")[0]["reason"] == "value"
    assert _review(q, "The detector latency was not 31 ms.")[0]["reason"] == "qualification"
    assert not _review("What was the sample frequency?", "Sample frequency was 10 Hz.")


def test_conditions_and_identifiers_do_not_transfer_to_another_sentence():
    q = "What was the nominal frequency? What was the actual frequency?"
    rated, actual = _review(q, "The nominal frequency was 10 MHz. In the actual trial the voltage was 5 V.")
    assert rated["status"] == "matched"
    assert actual["status"] == "partial" and actual["reason"] == "condition"
    q = "What batch size was used for fine-tuning? What learning rate was used during pre-training?"
    a, b = _review(q, "For pre-training, we used a batch size of 64.", "During fine-tuning the learning rate was 0.004.")
    assert a["reason"] == b["reason"] == "condition"
    q = "How large was the XR-75 detector? What was the aperture?"
    assert _review(q, "The XR-750 detector was 30 mm in diameter.")[0]["reason"] == "subject"
    q = "How often was the trigger set to 250 Hz? What was the cause?"
    assert _review(q, "The trigger was set to 1250 Hz.")[0]["reason"] == "value"


def test_bilingual_labels_are_bounded_and_do_not_echo_scope_notes():
    q = "相机帧率是多少？光源波长是多少？请核对原文。\nQUERY SCOPE: hidden text"
    first, second = _review(q, "The frame rate was 8 Hz.", "The wavelength of the light source was 810 nm.")
    assert first["status"] == second["status"] == "matched"
    assert [first["question"], second["question"]] == ["相机帧率是多少", "光源波长是多少"]
    assert len(_review("How was " + "a " * 180 + "detector calibrated? Was a shutter used?")[0]["question"]) <= 180


@pytest.mark.parametrize("packet_only", [True, False])
def test_reopen_checks_actual_click_targets_and_discards_stale_or_hidden_cues(packet_only):
    q = "What was the detector latency? What was the sample frequency? What is the wavelength?"
    passages = ["The detector latency was 30 ms.", "The sample frequency was 420 Hz.",
                "Additional settings were kept constant.", "All observations were conducted during winter.",
                "The wavelength was 500 nm."]
    rows = [{"id": str(i), "text": text, "meta": {
        "source_path": "Wavelength.md", "source_name": "Wavelength", "page_start": i, "page_end": i,
        "local_evidence_excerpt": text,
    }} for i, text in enumerate(passages, 1)]
    numbered, plan, paths = build_local_evidence_system_a_plan(rows)
    refs = {"hits": numbered, "prompt": q, "prompt_sig": hashlib.sha1(q.encode()).hexdigest()[:16]}
    record = {"role": "assistant", "id": 5, "content": _fallback_grounded_answer(q, rows[:4]), "meta": {
        "local_evidence_only": True, "refs_user_msg_id": 4, "local_evidence_review": [{"status": "stale"}],
        "canonical_hit_paths": paths, "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
    }}
    user = {"id": 4, "role": "user", "content": q}

    def render():
        before = deepcopy((record, refs))
        rec = enrich_messages_with_reference_render([user, record], {4: refs}, conv_id="demo",
                                                    render_packet_only=packet_only)[-1]
        assert before == (record, refs)
        return rec["meta"]

    meta = render()
    review = meta["local_evidence_review"]
    details = meta["paper_guide_contracts"]["render_packet"]["cite_details"]
    assert len(details) == 4
    assert details[0]["num"] == details[1]["num"]
    assert review[0]["anchors"] == [details[0]["anchor"]]
    assert review[1]["anchors"] == [details[1]["anchor"]]
    assert review[2]["status"] == "missing"
    record["content"] = record["content"].replace("420 Hz", "241 Hz")
    assert render()["local_evidence_review"][1]["status"] == "missing"
    user["content"] = "Which other paper?"
    assert "local_evidence_review" not in render()
    user["content"] = q
    refs["prompt_sig"] = "stale"
    assert "local_evidence_review" not in render()


def test_no_hits_shows_only_gaps_for_the_correct_owner():
    record = {"role": "assistant", "id": 5, "content": "No local results.", "meta": {
        "refs_user_msg_id": 4, "local_evidence_only": True,
        "answer_quality": {"minimum_ok": True, "has_hits": False},
    }}
    user = {"id": 4, "role": "user", "content": "How was calibration performed? Where is the sample?"}
    rec = enrich_messages_with_reference_render([user, record], {}, conv_id="demo")[-1]
    assert [row["status"] for row in rec["meta"]["local_evidence_review"]] == ["missing", "missing"]
    user["id"] = 3
    rec = enrich_messages_with_reference_render([user, record], {}, conv_id="demo")[-1]
    assert "local_evidence_review" not in rec["meta"]
