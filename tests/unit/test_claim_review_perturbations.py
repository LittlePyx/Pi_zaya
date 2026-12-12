"""Development probes for units, negation and otherwise identical propositions."""

from __future__ import annotations

import pytest

from kb.agent import verify_answer_citations
from kb.claim_quantity_review import exact_quantity_unverified
from kb.evidence_precision import opposite_proposition
from kb.numeric_condition_guard import check_claim_numeric_and_condition_support


@pytest.mark.parametrize(("claim", "passage", "supported"), [
    ("The measured response time was 30 ms", "The measured response time was 30 seconds.", False),
    ("The measured response time was 30 ms", "The measured response time was 0.030 seconds.", True),
    ("The measured response time was 30 ps", "The measured response time was 30 ns.", False),
    ("The sample contains 42 particles", "The sample contains 41 particles.", False),
    ("The detector uses 4 channels", "The detector uses 14 channels.", False),
    ("The detector uses 4 channels", "The detector uses four channels.", True),
    ("The new technique improved sensitivity", "The new technique did not improve sensitivity.", False),
    ("The detector reduced latency", "The detector increased latency.", False),
    ("The detector is faster than the baseline", "The detector is slower than the baseline.", False),
    ("The method never requires training", "The method requires training.", False),
    ("The device needs a calibration step", "The device needs no calibration step.", False),
    ("The reference data was collected with data augmentation", "The reference data was collected without data augmentation.", False),
    ("The module includes a temperature sensor", "The module does not include a temperature sensor.", False),
    ("The detector operates at 40 K", "The detector operates at 40 °C.", False),
    ("The estimate increases by 15%", "The estimate decreases by 15%.", False),
    ("The estimate increases by 15% (relative)", "The estimate increases by 15% (relative).", True),
])
def test_claim_review_perturbations(claim, passage, supported):
    report = verify_answer_citations(claim + " [1].", [{"text": passage, "meta": {"source_path": "sample.md"}}])
    assert report.total_claims == 1
    assert report.claims[0]["supported"] is supported, report.claims
    assert report.supported_claims == int(supported)
    assert report.unsupported_claims == int(not supported)


@pytest.mark.parametrize(("claim", "passage", "supported"), [
    ("5 seconds", "5 ms", False), ("0.001 s", "1 毫秒", True),
    ("30 ns", "30000 ps", True), ("3 皮秒", "3 纳秒", False),
    ("0.03 ms", "30 µs", True), ("50 μs", "0.05 milliseconds", True),
    ("25 nm", "25 mm", False), ("0.12 µm", "120 nm", True),
    ("4 GHz", "4 MHz", False), ("30 fps", "30 dB", False),
    ("39 ms", "0.039 s", True), ("30 ms", "0.0 s", False),
    ("0.03 s", "0.06 s and 0.03 ms", False), ("4 ms", "5 ms and 1 ms", False),
])
def test_explicit_quantities_respect_unit_families_and_scales(claim, passage, supported):
    assert check_claim_numeric_and_condition_support(
        f"The reference measurement was {claim} [1].", [f"The reference measurement was {passage}."],
    )[0] is supported


@pytest.mark.parametrize(("claim", "passage", "conflict"), [
    ("The detector operates at 0 °C", "The detector operates at 273.15 K", False),
    ("The detector operates at −20 °C", "The detector operates at 253.15 K", False),
    ("The detector operates at 25 K", "The detector operates at 25 °C", True),
    ("环境温度为 20 摄氏度", "环境温度为 293.15 开尔文", False),
    ("温度升高 3 °C", "温度升高 3 K", False),
    ("The detector needs exactly 64 photons", "The detector needs 63 photons", True),
    ("The exposure is less than 0.02 s", "The exposure is 0.01 s", False),
])
def test_temperature_and_count_review(claim, passage, conflict):
    assert exact_quantity_unverified(claim, passage) is conflict


@pytest.mark.parametrize(("claim", "passage", "conflict"), [
    ("该方法提高精度。", "该方法降低精度。", True),
    ("Model A increased latency.", "Model B reduced latency.", False),
    ("The detector needs a calibration step", "The detector needs no more than one calibration step", False),
    ("The system improved accuracy on A", "The system did not improve accuracy on B", False),
    ("The device is faster at 10 K", "The device is slower at 15 K", False),
    ("The module may increase noise", "The module may decrease noise", False),
    ("The module does not increase noise", "The module decreases noise", False),
    ("The system is not only faster", "The system is only faster", False),
    ("The system works without training", "The system works with and without training", False),
    ("The detector reports the signal", "The detector did not report the signal?", False),
])
def test_full_proposition_guard_keeps_conditions_and_modality(claim, passage, conflict):
    assert opposite_proposition(claim, passage) is conflict
