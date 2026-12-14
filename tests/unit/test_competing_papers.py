"""Competition for visible evidence in a mixed library. No fixture paper names."""
from __future__ import annotations

from copy import deepcopy

import pytest

from kb.agent import tools
from kb.multi_evidence_retrieval import diversify_evidence


def _hits(rows):
    return [
        {"id": str(i), "text": quote + " The rest of the study follows.",
         "meta": {"source_path": source + ".md", "chunk_id": str(i),
                  "local_evidence_excerpt": quote, "page_start": i, "page_end": i}}
        for i, (source, quote) in enumerate(rows, 1)
    ]


def _answer(query, hits, scope="library"):
    original = deepcopy(hits)
    text = tools._fallback_grounded_answer(query, hits, agent_notes={"research_run": {"query_scope": scope}})
    assert hits == original
    return text


@pytest.mark.parametrize("label", ["GRID42", "PR-81", "RX712"])
def test_last_visible_dataset_label_survives_a_generic_numerical_match(label):
    question = f"Orion 的 baseline correction 是什么？{label} 的环境测试在哪里？Vela 的默认采样频率是多少？"
    hits = _hits([
        ("A", "A calibrated baseline correction removed the offset."),
        ("A", "Orion implements baseline correction."),
        ("A", f"Orion was evaluated on the {label} data set."),
        ("A", "Additional details about the calibration."),
        ("A", "A sampling frequency of 80 Hz was chosen in another experiment."),
        ("B", "The default sampling frequency was 2.0 Hz for Orion."),
    ])
    for scope in ("library", "basket"):
        result = _answer(question, hits, scope)
        assert label in result and "[3]" in result
        assert "[1]" in result and "[6]" in result
    # Extra digits, an unshown continuation and internal scope notes are not a user request.
    other = question.replace(label, label + "0")
    hits[2]["text"] += " " + label + "0."
    assert "[5]" in _answer(other + "\nQUERY SCOPE: " + label, hits)


def test_library_prefers_an_earlier_explicit_phrase_to_a_redundant_third_paper():
    query = "Where is station RX710? How was calibration uncertainty evaluated? How are beacon pulses used?"
    hits = _hits([
        ("A", "Absolute calibration follows the earlier protocol."),
        ("B", "Station RX710 was placed on a platform."),
        ("B", "Our calibration uncertainty was 12% in this setting."),
        ("A", "The beacon pulses indicated the start of each recording."),
        ("C", "Only a preliminary pulse was recorded during warmup."),
    ])
    answer = _answer(query, hits)
    assert "beacon pulses" in answer and "[4]" in answer and "[5]" not in answer
    assert all(f"[{i}]" in answer for i in (1, 2, 3))
    for scope in ("basket", "current_paper", ""):
        assert "[5]" in _answer(query, hits, scope)
    assert "[5]" in _answer(query + " What happens during warmup?", hits)
    for key in ("local_phrase_match", "citation_plan_evidence_quote"):
        bound = deepcopy(hits)
        bound[-1]["meta"][key] = bound[-1]["meta"]["local_evidence_excerpt"]
        assert "[5]" in _answer(query, bound)
    # The phrase occurs only after the visible quote. It must not count.
    hits[3]["meta"]["local_evidence_excerpt"] = "each recording."
    assert "[5]" in _answer(query, hits)


def test_repeated_second_owner_hits_leave_room_for_the_other_subject():
    question = "Compare Atlas's laser arrays and Vega's noise floor. How is the temperature of Vega controlled?"
    hits = _hits([
        ("B", "Vega has a temperature controlled bench with an adjustable noise floor."),
        ("B", "Vega controlled the sensor temperature with cooling."),
        ("B", "The temperature was stable."),
        ("B", "We calibrated the amplifier."),
        ("A", "Tests confirmed laser arrays reached the threshold."),
        ("B", "The Vega array has a small noise floor."),
        ("B", "The Vega noise floor is due to the amplifier."),
        ("A", "Atlas used laser arrays with four detectors."),
        ("B", "Vega noise floor and temperature details."),
    ])
    original = deepcopy(hits)
    order = diversify_evidence(question, hits, top_k=6)
    assert order[0] == 0 and 4 in order[:6] and any(i in (5, 6, 8) for i in order[:6])
    assert sorted(order) == list(range(len(hits))) and hits == original


def test_first_subject_requires_an_unambiguous_paper_and_two_terms_from_the_same_passage():
    from kb.evidence_rank_slots import first_subject_passage
    from kb.multi_evidence_retrieval import _words

    comparison = "Compare Orion's thermal drift and Vega's noise floor"
    evidence = {1: ("a", {"orion", "thermal"}), 7: ("b", {"thermal", "drift"}),
                19: ("a", {"thermal", "drift"}), 21: ("a", {"thermal", "drift"})}
    assert first_subject_passage(comparison, _words, evidence, [1]) == 19
    assert first_subject_passage(comparison, _words, evidence, [1, 19]) == 21
    assert first_subject_passage(comparison, _words, evidence, [1, 19, 21]) is None
    evidence[7][1].add("orion")
    assert first_subject_passage(comparison, _words, evidence, [1]) is None


@pytest.mark.parametrize(("text", "eligible"), [
    ("The PWM nominal rate is 8 kHz but the PWM operated at 4 kHz.\nReferences\n[1] Other work.", True),
    ("PWM标称频率为8,000 Hz，实际PWM为4,000 Hz。", True),
    ("The PWM operated at 4 kHz while the PWM maximum was 8 kHz.", True),
    ("The PWM nominal rate is 8 kHz but the ADC operated at 4 kHz.", False),
    ("The PWM nominal rate is 8 kHz but the PWM operated at 4 Hz.", False),
    ("The PWM nominal rate is 8 kHz but the PWM operated at 8.0 kHz.", False),
    ("The PWM nominal rate is 8 kHz. The PWM operated at 4 kHz.", False),
    ("The PWM nominal rate is 8 kHz <!-- kb_page: 9 --> but the PWM operated at 4 kHz.", False),
    ("References\nThe PWM nominal rate is 8 kHz but the PWM operated at 4 kHz.", False),
    ("The PWM nominal delay is 8 ms but the PWM operated at 4 ms.", False),
])
def test_setting_comparison_needs_same_device_unit_and_sentence_on_one_page(text, eligible):
    from kb.evidence_rank_slots import paired_setting_slot
    from kb.multi_evidence_retrieval import _MEASURE_TYPES

    terms = ["pwm", "nominal", "actual", "frequency"]
    measures = [pattern for keys, pattern in _MEASURE_TYPES if keys.intersection(terms)]
    hits = _hits([("A", "PWM details."), ("B", "PWM description."), ("B", text)])
    evidence = {i: (hit["meta"]["source_path"], {"pwm"}) for i, hit in enumerate(hits)}
    assert paired_setting_slot(terms, measures, evidence, hits, [0, 1]) == ((1, 2) if eligible else None)
    assert paired_setting_slot(["pwm", "frequency"], measures, evidence, hits, [0, 1]) is None
    assert paired_setting_slot(terms, measures, evidence, hits, [0]) is None
    hits[2]["meta"]["page_end"] = 4
    assert paired_setting_slot(terms, measures, evidence, hits, [0, 1]) is None
