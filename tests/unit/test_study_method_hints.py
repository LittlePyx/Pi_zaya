"""An independent toy library. Article ownership is a soft cue only."""
from __future__ import annotations

from copy import deepcopy

import pytest

from kb.evidence_methods import MethodHints, method_requests, prioritize_methods


def test_reports_require_a_local_action_and_do_not_treat_every_number_as_a_measurement():
    assert MethodHints.read("We measured an aperture. Our team collected the measurements.").owned
    assert MethodHints.read("本文采用两个数据集，分别包含 320 个和 350 个样本。").data >= 2
    assert not MethodHints.read("We disagree. Other studies collected the data.").owned
    assert MethodHints.read("The map describes a baseline model in 2024.").metrics == 0
    assert MethodHints.read("The performance of their method was discussed in 2021.").comparison == 0
    report = MethodHints.read("We report precision, recall and F1. The baseline reached 77.2%.")
    assert report.owned and report.metrics == 3 and report.baseline
    assert report.weight((False, True, False, False)) > report.weight((True, False, False, False)) >= 1


@pytest.mark.parametrize("query", [
    "Which related work is cited? What are the metrics?",
    "A 额定频率是多少？采用什么数据集？",
    "What are the metrics? What is the wavelength?",
    "What is the batch size? Which models are used?",
    "How was Zenith-X2 trained? How was Titan-Y3 evaluated?",
    "How was the baseline measured?",
])
def test_method_cues_cannot_override_specific_subjects_measurements_or_reference_requests(query):
    assert not method_requests(query)


def test_method_prior_preserves_the_first_result_and_cannot_promote_a_nonmatch():
    parts = method_requests("What dataset is used? Which evaluation metrics were reported?")
    bodies = [
        "We present the overall method for identification.",
        "Other groups have used a similar dataset in previous studies.",
        "Prior work considered many metrics.",
        "We collected a dataset of 1200 observations for training and testing.",
        "We report accuracy and recall as evaluation metrics.",
        "We report accuracy and recall and F1 on an unrelated dataset with 2500 images.",
    ]
    pools = [[(-5.0, 1), (-4.0, 3)], [(-5.0, 2), (-4.0, 4)]]
    order = list(range(len(bodies)))
    before = deepcopy((bodies, pools, order))
    ranked = prioritize_methods(parts, bodies, pools, order)
    assert ranked[:3] == [0, 3, 4] and ranked[-1] == 5 and sorted(ranked) == order
    assert (bodies, pools, order) == before
    assert prioritize_methods([], bodies, pools, order) == order
    assert prioritize_methods(parts, bodies, pools[:1], order) == order


def test_extra_seat_goes_to_a_strong_match_for_the_underrepresented_question():
    requests = method_requests("How are readings obtained? Which signals are averaged?")
    bodies = ["Field notes."] * 6
    pools = [[(-9, 0), (-10, 1), (-8, 3)], [(-4, 2), (-3, 4)]]
    assert prioritize_methods(requests, bodies, pools, list(range(6))) == [0, 1, 2, 4, 3, 5]
    # A very weak match must not win simply because the other part has more seats.
    pools[1][-1] = (-0.1, 4)
    assert prioritize_methods(requests, bodies, pools, list(range(6))) == list(range(6))
    assert prioritize_methods(requests, bodies, [[], pools[1]], list(range(6))) == list(range(6))
