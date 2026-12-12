from __future__ import annotations

import json
from pathlib import Path

import pytest

from kb.agent import verify_answer_citations
from kb.agent.runner import build_agent_trace_for_completed_answer
from kb.agent.tools import verify_answer_citations as tool_verify
from kb.agent.verifier import verify_answer_citations as lexical_verify
from kb.claim_entailment_benchmark import evaluate_binary_claim_support
from kb.claim_polarity_guard import explicit_operation_conflict
from kb.claim_quantity_review import exact_quantity_unverified, quantities_swap_conditions


def _hit(body, page=7, **kwargs):
    return {"text": body, "meta": {"source_path": "study.md", "page_start": page, "page_end": page, **kwargs}}


@pytest.mark.parametrize(("claim", "passage", "reason"), [
    ("The detector requires calibration", "The detector does not require calibration.", "claim_polarity_mismatch"),
    ("The circuit reduces output noise", "The circuit increases output noise.", "claim_polarity_mismatch"),
    ("The training pipeline uses data augmentation", "We ran the training pipeline without data augmentation.", "claim_polarity_mismatch"),
    ("The sensor operates at 5 °C", "The sensor operates at 5 K.", "claim_quantity_unverified"),
    ("The survey contains exactly 64 participants", "The survey contains only questionnaire responses.", "claim_quantity_unverified"),
    ("Group A recorded 35 samples and Group B recorded 52 samples", "Group A recorded 52 samples and Group B recorded 35 samples.", "numeric_condition_mismatch"),
])
def test_claim_checks_reject_keyword_overlap_without_altering_frozen_control(claim, passage, reason):
    answer = claim + " [1]."
    hits = [_hit(passage)]
    assert lexical_verify(answer, hits).supported_claims == 1
    checked = verify_answer_citations(answer, hits)
    assert checked.claims[0]["unsupported_reason"] == reason
    assert checked.claims[0]["citation_binding"] == "mismatch"
    assert checked.claims[0]["matched_sources"][0]["page_start"] == 7
    assert "granularity" not in checked.claims[0]
    assert checked.evidence_status == "insufficient"
    assert checked.supported_claims == 0 and checked.unsupported_claims == 1
    assert checked.support_ratio == 0
    assert "no_supported_claims" in checked.evidence_status_reasons


@pytest.mark.parametrize(("claim", "passage"), [
    ("The camera does not require calibration", "The camera does not require calibration."),
    ("The camera filters stray light and stores sharp frames", "The camera stores sharp frames and filters stray light in a single pass."),
    ("The detector discards noisy frames and retains clear frames", "The detector retains clear frames and discards noisy frames."),
    ("The shutter exposure lasts 0.025 seconds", "The shutter exposure lasts 25 ms."),
    ("The study enrolls exactly twelve participants", "The study enrolls 12 participants from the region."),
    ("The survey has exactly one million samples", "We used 1,000,000 samples in the survey."),
    ("The method not only stores useful observations but also reports errors", "The method stores useful observations and reports errors."),
])
def test_positive_paraphrases_and_unit_conversions(claim, passage):
    checked = verify_answer_citations(claim + " [1].", [_hit(passage)])
    assert checked.evidence_status == "grounded", checked.claims
    assert checked.supported_claims == 1


def test_chinese_english_and_conservative_scope():
    assert explicit_operation_conflict("该算法没有使用数据增强", "This algorithm uses data augmentation.")
    assert explicit_operation_conflict("该算法经过监督微调", "This algorithm works without supervised fine-tuning.")
    assert not explicit_operation_conflict("该算法不需要使用数据增强", "This algorithm uses data augmentation.")
    assert not explicit_operation_conflict("该算法不使用数据增强", "The paper studies image processing.")
    assert not explicit_operation_conflict("该算法不使用数据增强", "The paper studies models with and without data augmentation.")
    assert not exact_quantity_unverified("实验共计三十万条记录", "A total of 300,000 records.")
    assert exact_quantity_unverified("实验恰好使用三十万条记录", "The study used many records.")
    assert exact_quantity_unverified("耗时 4 秒", "耗时 40 毫秒")
    assert not exact_quantity_unverified("耗时 0.04 秒", "耗时 40 毫秒")
    assert not exact_quantity_unverified("less than 4 seconds", "Elapsed time was 0.1 seconds.")
    assert not exact_quantity_unverified("Figure 6 and Equation (4)", "See the full paper.")
    assert quantities_swap_conditions("A组为20人，B组为32人", "A组为32人，B组为20人")
    assert quantities_swap_conditions("The first phase costs 300 and the remaining phases cost 100.",
                                      "The first phase costs 100, other phases cost 300.")
    assert not quantities_swap_conditions("Group A recorded 53, Group B recorded 49.",
                                          "Group B recorded 49, Group A recorded 53.")


def test_canonical_quote_and_citations_do_not_borrow_support():
    claim = "The camera requires calibration [1]."
    hits = [_hit("The camera requires calibration.", citation_plan_evidence_quote="The camera does not require calibration."),
            _hit("The camera requires calibration.", 9)]
    row = verify_answer_citations(claim, hits).claims[0]
    assert row["unsupported_reason"] == "claim_polarity_mismatch"
    assert row["matched_sources"][0]["evidence_preview"] == "The camera does not require calibration."
    assert [r["citation_index"] for r in row["matched_sources"]] == [1]
    assert verify_answer_citations(claim.replace("[1]", "[2]"), hits).claims[0]["granularity"] == "verbatim"
    heading = _hit("Unrelated extract.", heading_path="Camera calibration")
    assert verify_answer_citations(claim, [heading]).claims[0]["unsupported_reason"] == "claim_passage_missing"
    long_claim = "The camera retained " + "additional detailed records of " * 12 + "exactly sixty samples [1]."
    row = verify_answer_citations(long_claim, [_hit("The camera retained additional detailed records of the test.")]).claims[0]
    assert len(row["text"]) == 280 and row["unsupported_reason"] == "claim_quantity_unverified"


def test_tool_and_completed_trace_count_the_same_local_claims():
    hits = [_hit("The sensor records temperature. The sensor does not require calibration.")]
    answer = "The sensor records temperature [1]. The sensor requires calibration [1]."
    report = verify_answer_citations(answer, hits).to_dict()
    assert (report["supported_claims"], report["unsupported_claims"], report["support_ratio"]) == (1, 1, 0.5)
    assert report["evidence_status"] == "needs_review"
    assert tool_verify(answer, hits)["verification"] == report
    trace = build_agent_trace_for_completed_answer(query="What does the sensor require?", answer=answer, evidence_hits=hits)
    assert trace["verification"] == report
    assert trace["summary"]["supported_claims"] == 1
    assert not verify_answer_citations("The sensor requires calibration [9].", hits).claims[0]["supported"]


def test_frozen_examples_compare_against_the_unchanged_control():
    fixture = json.loads((Path(__file__).resolve().parents[2] / "docs/claim_entailment_eval_v1.json").read_text(encoding="utf-8"))
    control = evaluate_binary_claim_support(fixture, lexical_verify)["binary_metrics"]
    current = evaluate_binary_claim_support(fixture, verify_answer_citations)["binary_metrics"]
    assert current["entailment_recall"] == control["entailment_recall"] == 1.0
    assert current["contradiction_false_support_rate"] == 0
    assert current["insufficient_false_support_rate"] == 0


def test_fourth_citation_cannot_hide_a_counterexample_beyond_the_lexical_preview():
    claim = "The detector requires calibration [1, 2, 3, 4]."
    hits = [_hit("The detector requires calibration.", page=n) for n in range(1, 4)]
    hits.append(_hit("The detector does not require calibration.", page=4))
    report = verify_answer_citations(claim, hits)
    assert report.claims[0]["unsupported_reason"] == "claim_polarity_mismatch"
    assert report.claims[0]["matched_evidence_count"] == 4
    assert {s["citation_index"] for s in report.claims[0]["matched_sources"]} == {1, 2, 3, 4}
