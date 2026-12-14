from __future__ import annotations

import re

import pytest

from kb.agent import verify_answer_citations
from kb.claim_quantity_review import copied_value_changed


@pytest.mark.parametrize(("original", "changed"), [
    ("The design uses a numerical aperture of 0.62 for the objective.", "0.72"),
    ("The noise level drops by up to 9.2 dB at half the nominal current.", "8.2"),
    ("The experiment gave a dimensionless index of 0.014 at room temperature.", "0.14"),
])
def test_numeric_edits_of_an_otherwise_identical_claim_require_review(original, changed):
    hits = [{"text": original, "meta": {"source_path": "optics.md"}}]
    assert verify_answer_citations(original[:-1] + " [1].", hits).supported_claims == 1
    edited = re.sub(r"\d+\.\d+", changed, original, count=1)
    report = verify_answer_citations(edited[:-1] + " [1].", hits)
    assert report.total_claims == 1 and report.supported_claims == 0
    assert report.claims[0]["unsupported_reason"] == "claim_quantity_unverified"


@pytest.mark.parametrize(("claim", "source", "changed"), [
    ("物镜的数值孔径为 0.65。", "物镜的数值孔径为 0.55。", True),
    ("该仪器增益最高达到 3.2 dB。", "该仪器增益最高达到 2.2 dB。", True),
    ("The measured bias was −0.5", "The measured bias was 0.5.", True),
    ("The measured bias was −0.5", "The measured bias was -0.50.", False),
    ("The measured bias was 0.5", "The measured bias was 0.50.", False),
    ("The amplitude peaks at 1,200", "The amplitude peaks at 1200.", False),
    ("The device has at least 5 channels", "The device has at least 10 channels.", False),
    ("Measured radius is about 1.3", "Measured radius is about 1.31", False),
    ("The time was 3 ms", "The time was 0.003 s", False),
    ("The measured ratio was 0.23", "The measured ratio was 23 %.", False),
    ("The measured ratio was 0.003", "The measured ratio was 3e-3.", False),
    ("The measured value was 10 dB", "The measured value was 40 dBm.", False),
    ("The measurements in Figure 3", "The measurements in Figure 4", False),
    ("The recorded gain reached 9.8 dB in trial A", "The recorded gain reached 8.9 dB in trial B", False),
])
def test_context_keeps_qualifiers_signs_and_equivalent_numeric_formats(claim, source, changed):
    assert copied_value_changed(claim, [source]) is changed


def test_context_must_be_witnessed_in_one_passage():
    claim = "The measured value was 1.1 at the highest setting"
    other = claim.replace("1.1", "1.2")
    assert not copied_value_changed(claim, [other, claim])
    assert not copied_value_changed(claim, ["The measured value was 1.2", "at the highest setting"])
    assert copied_value_changed(claim, ["A panel. " + other.replace("at the", "at\nthe") + "."])


def test_literal_numeric_context_avoids_compiling_impossible_matches(monkeypatch):
    compiled = []
    original = re.compile

    def recording(pattern, *args, **kwargs):
        compiled.append(pattern)
        return original(pattern, *args, **kwargs)

    claim = "At C++ (mode A) the tested gain was 7 dB near room temperature"
    with monkeypatch.context() as patch:
        patch.setattr(re, "compile", recording)
        split = copied_value_changed(claim, ["At C++ (mode A) the tested gain was 9", "dB near room temperature"])
        before = len(compiled)
        changed = copied_value_changed(claim, [claim.replace("7 dB", "9\ndB")])
    assert not split and not before
    assert changed and compiled
