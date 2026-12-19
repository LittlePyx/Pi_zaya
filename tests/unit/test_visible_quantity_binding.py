"""The visible review must keep the quantity with the field that reports it."""
from __future__ import annotations

import pytest

from kb.visible_evidence_review import VisibleExcerpt, review_visible_excerpts


def review(question: str, *lines: str) -> dict:
    rows = review_visible_excerpts(
        question + "? What dataset was collected?",
        [VisibleExcerpt(f"ref-{i}", text) for i, text in enumerate(lines)],
    )
    assert len(rows) == 2
    return rows[0]


# The number can be correct somewhere else in the same excerpt. Only the
# statement reporting the requested quantity should get the matching anchor.
PAIRS = [
    ("Was the batch size 32",
     "The batch size was 32 and we trained for 64 epochs.",
     "The batch size was 64 and we trained for 32 epochs."),
    ("Was the learning rate 0.05",
     "The learning rate was 0.05 and weight decay was 0.001.",
     "The learning rate was 0.001 and weight decay was 0.05."),
    ("Was weight decay 0.03",
     "With a learning rate of 0.01, weight decay was 0.03.",
     "With a learning rate of 0.03, weight decay was 0.01."),
    ("Did they use 80 epochs",
     "They used 80 epochs with a batch size of 20.",
     "They used 20 epochs with a batch size of 80."),
    ("Was the batch size 32 for pre-training",
     "For pre-training the batch size was 32 and for fine-tuning it was 64.",
     "For pre-training the batch size was 64 and for fine-tuning it was 32."),
    ("Was the pre-training batch size 16",
     "Pre-training used batch size 16, whereas fine-tuning used batch size 8.",
     "Pre-training used batch size 8, whereas fine-tuning used batch size 16."),
    ("Was the nominal frequency 20 Hz",
     "The nominal frequency was 20 Hz and the actual frequency was 12 Hz.",
     "The nominal frequency was 12 Hz and the actual frequency was 20 Hz."),
    ("Was the latency 20 ms", "The latency was 20 ms.", "The latency was 20 s."),
    ("Was the latency 20 ms", "The latency was 20 ms and the interval was 50 ms.",
     "The latency was 50 ms and the interval was 20 ms."),
    ("Was the frequency 10 MHz", "The frequency was 10 MHz.", "The frequency was 10 mHz."),
    ("Was the wavelength 650 nm", "The wavelength was 650 nm.", "The wavelength was 650 mm."),
    ("Was the accuracy 90%", "The accuracy was 90%.", "The accuracy was 90.0 points."),
    ("Was the offset 3", "The offset was +3.", "The offset was −3."),
    ("Was the offset -3", "The offset was −3.", "The offset was 3."),
    ("Was the learning rate 4e-3", "The learning rate was 4e−3.", "The learning rate was 4e-4."),
    ("Was the learning rate 4e-3", "The learning rate was 0.004.", "The learning rate was 0.0004."),
    ("Was the batch size 32", "The batch size was 32.", "The batch size was 32,768."),
    ("Was the batch size 32768", "The batch size was 32,768.", "The batch size was 32."),
    ("批量大小是32吗", "批量大小为32，训练了64轮。", "批量大小为64，训练了32轮。"),
    ("批量大小是32吗", "The batch size was 32 for 64 epochs.", "The batch size was 64 for 32 epochs."),
    ("学习率是0.01吗", "学习率为0.01，权重衰减为0.05。", "学习率为0.05，权重衰减为0.01。"),
    ("延迟是20毫秒吗", "延迟为20毫秒。", "延迟为20秒。"),
]


@pytest.mark.parametrize("question,positive,negative", PAIRS)
def test_only_the_correct_assignment_is_a_term_match(question, positive, negative):
    row = review(question, negative)
    assert row["status"] == "partial" and row["anchors"] == ["ref-0"]
    assert row["reason"] in {"unit", "value", "condition"}
    row = review(question, positive)
    assert row["status"] == "matched" and row["anchors"] == ["ref-0"]
    for a, b, wanted in [(negative, positive, "ref-1"), (positive, negative, "ref-0")]:
        row = review(question, a, b)
        assert row["status"] == "matched" and row["anchors"] == [wanted]


def test_only_values_assigned_to_the_requested_parameter_count():
    question = "What batch size was used"
    for text in ("The batch size and learning rate of 0.01 were recorded.",
                 "Batch size varied during 30 epochs.", "The batch size was reported in Table 32."):
        assert review(question, text)["reason"] == "value"
    assert review(question, "The batch size was set to 32.")["status"] == "matched"


def test_two_explicit_values_follow_their_respective_settings():
    question = "Were batch size 32 and learning rate 0.01 used"
    assert review(question, "The learning rate was 0.01 and batch size was 32.")["status"] == "matched"
    assert review(question, "The learning rate was 32 and batch size was 0.01.")["reason"] == "value"
    assert review(question, "The learning rate was 0.01. Batch size was 32.")["status"] != "matched"


def test_unit_does_not_become_the_subject_of_an_independent_followup():
    rows = review_visible_excerpts("Was the frequency 10 Hz? Was the latency 20 ms?", [
        VisibleExcerpt("f", "The frequency was 10 Hz."), VisibleExcerpt("t", "The latency was 20 ms."),
    ])
    assert [(r["status"], r["anchors"]) for r in rows] == [("matched", ["f"]), ("matched", ["t"])]
    assert review("Was KitB latency 20 ms", "KitC latency was 20 ms.")["reason"] == "subject"


@pytest.mark.parametrize("prompt,correct,wrong", [
    ("Was the offset -3? Was the offset +3?", "The offset was −3.", "The offset was +3."),
    ("Was the frequency 20 mHz? Was the frequency 20 MHz?",
     "The frequency was 20 mHz.", "The frequency was 20 MHz."),
    ("Was the accuracy 75? Was the accuracy 75%?", "The accuracy was 75.", "The accuracy was 75%."),
])
def test_similar_questions_with_distinct_quantities_do_not_collapse(prompt, correct, wrong):
    excerpts = [VisibleExcerpt("first", correct), VisibleExcerpt("second", wrong)]
    rows = review_visible_excerpts(prompt, excerpts)
    assert [(r["status"], r["anchors"]) for r in rows] == [("matched", ["first"]), ("matched", ["second"])]
    assert not review_visible_excerpts("Was the offset -3? Was the offset -3?", excerpts)


@pytest.mark.parametrize("question,passage,reason", [
    ("Was the batch size 32", "We set the batch size to 32 with 224 × 224 crops.", ""),
    ("Was the latency 20 ms", "The latency was $20$ ms.", ""),
    ("Was the frequency 1000 Hz", "The frequency of the two sources was 1,000 Hz.", ""),
    ("Was the accuracy 80%", r"The accuracy was 80\%.", ""),
    ("Was the offset 3", "The offset was 3/4.", "qualification"),
    ("Was the power 20 mW", "The power was 20 W.", "unit"),
    ("Was the batch size 32", "The batch size was 32K.", "unit"),
    ("Was the batch size 640", "We used 640 samples as the batch size.", ""),
    ("Was weight decay 0.1", "Weight decay was 0.1, and the two rates were 1 and 2 respectively.", ""),
    ("Was 20 ms the latency", "The latency was 5 ms and the delay between trials was 20 ms.", "value"),
    ("Were there 64 iterations", "Batch size and iterations were 64 and 500 respectively.", "qualification"),
    ("What was the latency", "The latency was given as 20 ms.", ""),
    ("What was the latency", "The latency was 20 kHz and the interval was 50 ms.", "unit"),
    ("What was the wavelength", "The wavelength was 30 but the other length was 10 nm.", "unit"),
    ("Was the frequency 20", "The frequency was 20 s and the signal oscillated at 5 Hz.", "unit"),
    ("Was the frequency 9 Hz", "We used a reference frequency (9 Hz).", ""),
    ("Was the wavelength 610 nm", r"The wavelength of $\lambda = 610$ nm was chosen.", ""),
    ("Was the power 4 nW", "Power at the detector plane: 4 nW.", ""),
    ("Was the sampling rate 5 kHz", "The sampling rate for each channel was set to 5 kHz.", ""),
    ("Was the frame rate 3 Hz", "Image data (frame rate, 3 Hz) were recorded.", ""),
    ("Was the central frame rate 12 Hz", "The central frame rate was 12 Hz and the outer frame rate was 4 Hz.", ""),
    ("Was the central frame rate 4 Hz",
     "The central frame rate was 12 Hz and the outer frame rate was 4 Hz.", "condition"),
    ("Was the outer frame rate 4 Hz", "The central frame rate was 12 Hz and the outer frame rate was 4 Hz.", ""),
    ("What was the latency", "After 50 ms of warmup, latency was measured.", "value"),
    ("Was the initial learning rate 0.007", "We set the initial learning rate as 0.007.", ""),
    ("Was the initial learning rate 0.001", r"The initial learning rate $\eta_0$ was set to $10^{-3}$.", ""),
    ("Was the initial learning rate 0.002", "The initial learning rate $2e^{-3}$ dropped to $2e^{-6}$.", ""),
    ("Was the initial learning rate 2e-6", "The initial learning rate $2e^{-3}$ dropped to $2e^{-6}$.", "value"),
    ("Was the learning rate 3e-5", r"The learning rate was $3 \times 10^{-5}$.", ""),
    ("Was the learning rate 3", r"The learning rate was $3 \times 10^{-5}$.", "value"),
    ("Was the learning rate 0.05", "The learning rate was 0.05%.", "unit"),
    ("Was the learning rate 0.01", "The learning rate was 0.01–0.04.", "qualification"),
    ("Was the offset 2", "The offset was 2 ± 0.3.", "qualification"),
    ("Was the offset 3", "The offset was 30 in 3 experiments.", "value"),
    ("Was the latency 20 ms", "The latency was reported as 20 milliseconds.", ""),
    ("Was the latency 20 ms", "The latency was 20 μs.", "unit"),
    ("Was the batch size 32", "We never used a batch size of 32.", "qualification"),
    ("Was the batch size 32", "The batch size was discussed in Figure 32 [32].", "value"),
    ("Was the pre-training batch size 32", "For pre-training, the batch size was 32, and for fine-tuning it was 8.", ""),
    ("What was the pre-training batch size",
     "We used a learning rate of 0.01 for pre-training and a batch size of 48 for fine-tuning.", "condition"),
])
def test_boundary_and_assignment_controls(question, passage, reason):
    row = review(question, passage)
    assert row["reason"] == reason
    assert row["status"] == ("partial" if reason else "matched")


@pytest.mark.parametrize("packet_only", [False, True])
def test_reopening_an_answer_rebuilds_the_numeric_review_from_visible_citations(packet_only):
    import hashlib

    from api.chat_render import enrich_messages_with_reference_render
    from api.local_evidence_render import build_local_evidence_system_a_plan
    from kb.agent.tools import _fallback_grounded_answer

    prompt = "Was the batch size 32? Did they use 32 epochs?"
    texts = ["The batch size was 64 and we trained for 32 epochs.", "We used a batch size of 32 for 64 epochs."]
    hits = [{"text": s, "id": str(i), "meta": {
        "source_path": "lab.md", "page_start": i, "page_end": i, "local_evidence_excerpt": s,
    }} for i, s in enumerate(texts, 1)]
    numbered, plan, paths = build_local_evidence_system_a_plan(hits)
    refs = {"hits": numbered, "prompt": prompt, "prompt_sig": hashlib.sha1(prompt.encode()).hexdigest()[:16]}
    messages = [
        {"id": 1, "role": "user", "content": prompt},
        {"id": 2, "role": "assistant", "content": _fallback_grounded_answer(prompt, hits), "meta": {
            "local_evidence_only": True, "refs_user_msg_id": 1, "canonical_hit_paths": paths,
            "local_evidence_review": [{"status": "stale"}],
            "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
        }},
    ]
    rendered = enrich_messages_with_reference_render(messages, {1: refs}, conv_id="lab", render_packet_only=packet_only)
    meta = rendered[-1]["meta"]
    details = meta["paper_guide_contracts"]["render_packet"]["cite_details"]
    anchors = {r["page_start"]: r["anchor"] for r in details}
    assert [(r["status"], r["anchors"]) for r in meta["local_evidence_review"]] == [
        ("matched", [anchors[2]]), ("matched", [anchors[1]]),
    ]


@pytest.mark.parametrize("good,bad,source", [
    ("微调训练了12轮吗", "微调训练了50轮吗", "We trained for 50 epochs and fine-tuned for 12 epochs."),
    ("微调训练了12轮吗", "微调训练了50轮吗", "The network was fine-tuned for 12 epochs."),
    ("中心区域帧率是12 Hz吗", "中心区域帧率是6 Hz吗",
     "The central region had a frame rate of 12 Hz, with the full scene delivered at a frame rate of 6 Hz."),
    ("全局帧率是3 Hz吗", "全局帧率是9 Hz吗", "The local frame rate was 9 Hz and the global frame rate was 3 Hz."),
    ("峰值电压是5 V吗", "峰值电压是7 V吗", "The peak voltage was 5 V and the current was 7 mA."),
    ("温度是280 K吗", "温度是200 K吗", "At a temperature of 280 K we performed 200 trials."),
])
def test_chinese_questions_keep_english_conditions_and_units(good, bad, source):
    rows = [review_visible_excerpts(q + "？用的是什么数据集？", [VisibleExcerpt("ref", source)])[0]
            for q in (good, bad)]
    assert [(r["status"], r["anchors"]) for r in rows] == [("matched", ["ref"]), ("partial", ["ref"])]
