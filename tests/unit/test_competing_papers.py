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


def test_two_operating_conditions_precede_a_second_round_of_shared_terms():
    prompt = ("What were the nominal and actual PWM frequency and cutoff? "
              "Which PWM frequency was used in the calibration?")
    hits = _hits([
        ("C", "The survey focuses on the full experiment."),
        ("A", "The nominal and actual PWM frequency and cutoff require a new instrument."),
        ("B", "The nominal and actual cutoff for each PWM is detailed elsewhere."),
        ("C", "We used the PWM frequency of 15 kHz in the calibration."),
        ("D", "A calibration at a PWM frequency of 20 kHz took place in spring."),
        ("D", "Calibration with a PWM frequency has many applications."),
        ("A", "The rated PWM is 8 kHz but the PWM operated at 4 kHz."),
    ])
    original = deepcopy(hits)
    order = diversify_evidence(prompt, hits, top_k=6)
    assert order[0] == 0 and set(order[:6]) == {0, 1, 2, 3, 4, 6}
    assert order.index(6) < order.index(1)
    assert hits == original and sorted(order) == list(range(len(hits)))


@pytest.mark.parametrize("heading", ["References", "## References", "VI. Works cited", "参考文献", "Bibliography:"])
def test_reference_tail_does_not_hide_the_last_measurement(heading):
    from kb.evidence_coverage import ranking_body
    from kb.evidence_priorities import regional_scores
    from kb.evidence_questions import question_parts

    question = "What were the rated and actual PWM frequency? How is the ADC calibrated?"
    parts = question_parts(question)
    lead = "The rated PWM is 21 kHz whereas the PWM operated at 13 kHz."
    refs = "[1] Author. ADC calibration. Opt. 5, 201–212 (2018).\n[2] Reviewer. J. Data 9, 51–54 (2023)."
    text = f"{lead}\n{heading}\n{refs}"
    row, = _hits([("A", text)])
    original = deepcopy(row)
    assert ranking_body(row, question) == lead
    assert ranking_body(row, "List the references") == row["text"]
    assert ranking_body(dict(row, text=lead + " References to other sources.\n" + refs), question).endswith(refs)
    assert ranking_body(dict(row, text=lead + "\n" + heading + "\nNo bibliography here."), question).endswith("here.")
    first, second = regional_scores(parts, [row], [{}, {}])[0]
    assert first > 0 and second == 0
    assert row == original


def test_operating_values_get_credit_for_the_correct_condition_and_same_device_only():
    from kb.evidence_priorities import regional_scores
    from kb.evidence_questions import question_parts

    parts = question_parts("What were the rated and actual PWM frequency? What actual PWM frequency was used?")
    rows = _hits([("A", line) for line in [
        "The rated PWM frequency is 21 kHz but the PWM operated at 12 kHz.",
        "The rated PWM frequency is 21 kHz but the ADC operated at 12 kHz.",
        "The rated PWM frequency is 21 kHz but the PWM operated at 12 Hz.",
        "The rated PWM frequency is 21 kHz.",
        "The actual PWM frequency is 12 kHz.",
    ]])
    paired, mixed, units, rated, running = regional_scores(parts, rows, [{}, {}])
    assert paired[0] > max(mixed[0], units[0], rated[0], running[0])
    assert running[1] > rated[1]


def test_repeated_experiment_date_can_yield_to_its_measurement_without_losing_identity():
    query = ("In the observation of RX785, how far away was the station? "
             "What frequency interval was covered during the calibration? "
             "What was the bound across detector classes?")

    def answer(*, label="RX785", measurement="The station lies at a distance of 630 km.",
               observation="The observation of RX785 was made on August 14.", whole=True):
        hits = _hits([("A", sentence) for sentence in [
            f"Statistics of the detector class for {label} were calculated.",
            observation,
            f"The frequency rose from 22 Hz to 71 Hz during the calibration of {label}.",
            f"The bound across detector classes for {label} is 1 in 280 hours.",
            measurement,
            "The frequency of the station measured last summer was 35 Hz.",
        ]])
        if whole:
            hits[1]["text"] = observation
        return _answer(query, hits)

    result = answer()
    assert all(s in result for s in ["630 km", "RX785", "22 Hz", "71 Hz", "1 in 280 hours"])
    assert "[2]" not in result
    assert "[2]" in answer(label="this installation")
    assert "[2]" in answer(observation="The observation of RX785 was made at a distance of 770 km.")
    for whole in (True, False):
        assert "[5]" not in answer(measurement="For TX490, the source lies at a distance of 630 km.", whole=whole)


def test_only_an_incidental_contrast_can_give_way_to_the_reported_score():
    query = "Orion 的 next pulse prediction 怎样生成负例？预训练 batch size 和步数是什么？AuroraSet v3.0 的评估结果如何？"

    def answer(contrast, prompt=query):
        return _answer(prompt, _hits([
            ("other", "For AuroraSet v3.0 our method achieved about 4% improvement over the reference."),
            ("main", "We train with batch size of 128 for 20,000 steps to minimize the next pulse prediction loss."),
            ("main", "For next pulse prediction, the next pulse is the actual pulse 50% of the time "
                     "and a random pulse with a negative label 50% of the time."),
            ("main", "Measurements for several baselines include 12.5%, 16.3%, 38.5%, 44%, 50.3%, "
                     "52.7%, 73% and 80% before reaching AuroraSet v3.0 accuracy of 83.2%."),
            ("aux", contrast),
            ("last", "A batch size of 140 was used for primary training."),
        ]))

    for line in ("Unlike Orion, we use next pulse prediction for calibration.",
                 "Different from next pulse prediction for Orion, we use synthetic trials.",
                 "与 Orion 的 next pulse prediction 不同，我们采用合成实验。"):
        result = answer(line)
        assert "[5]" not in result and all(f"[{i}]" in result for i in range(1, 5))
        assert "[5]" in answer(line, "对比" + query)
    assert "[5]" in answer("Unlike test systems, we use next pulse prediction with Orion.")
    assert "[5]" in answer("Unlike next pulse prediction for Orion, we use a score of 90%.")


def test_a_device_mention_in_a_third_paper_cannot_hide_the_other_count():
    question = ("How many Y52 sensors and what inference batch size were used for Carina satellite measurements? "
                "By contrast, how many CCD arrays were used for Draco particle tracking?")
    rows = [
        ("A", "We used 3 Y52 sensors for inference at a batch size of 12."),
        ("B", "Draco uses CCD arrays for particle tracking within its calibration experiment."),
        ("C", "We also benchmark Y52 sensors here. Their speed improved by 62%."),
        ("A", "Carina includes satellite measurements in the inference scheme."),
        ("B", "For particle tracking we distribute the observations across 31 CCD arrays."),
        ("A", "Details about calibration."),
    ]
    answer = _answer(question, _hits(rows))
    assert "31 CCD arrays [5]" in answer and "[3]" not in answer
    assert all(f"[{i}]" in answer for i in (1, 2, 4))
    assert "[3]" in _answer(question, _hits(rows), "basket")
    assert "[3]" in _answer(question.replace("By contrast, ", ""), _hits(rows))
    for index, text in [
        (0, "We used Y52 sensors for inference at a batch size of 12."),
        (0, "We used 3 Y53 sensors for inference at a batch size of 12."),
        (1, "We use CCD arrays for particle tracking."),
        (2, "We benchmark 8 Y52 sensors here."),
        (4, "For particle tracking we use CCD arrays only across 31 pairs."),
        (4, "We distribute data to 31 CCD arrays."),
        (4, "For particle tracking we will use 31 CCD arrays."),
    ]:
        changed = rows.copy()
        changed[index] = changed[index][0], text
        assert "[3]" in _answer(question, _hits(changed)), text
