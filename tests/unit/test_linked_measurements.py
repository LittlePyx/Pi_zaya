from __future__ import annotations

from collections import Counter
from copy import deepcopy

import pytest

from kb.evidence_fields import field_value, parameter_support, requested_fields
from kb.evidence_priorities import reorder
from kb.evidence_questions import question_parts
from kb.evidence_source_focus import PaperPostings, linked_measurements
from kb.tokenize import tokenize


def _hit(i, path, text):
    return {
        "id": str(i), "text": text,
        "meta": {"source_path": path + ".md", "chunk_id": str(i), "page_start": 1, "page_end": 1},
    }


_TOPIC = "How does the receiver alternate its complementary pulses?"
_FOLLOW = "What sampling rate was used in that receiver experiment?"
_METHOD = "The receiver transmits the complementary pulses alternately to suppress noise."
_QUERY = "How were the measurements calibrated? " + _TOPIC + " " + _FOLLOW


def _ranking_case():
    hits = [
        _hit(1, "setup", "The calibration apparatus was mounted at a distance."),
        _hit(2, "setup", "The supplementary material describes calibration."),
        _hit(3, "pulse", _METHOD),
        _hit(4, "speech", "The sampling rate was 12 % of the original speech data."),
        _hit(5, "setup", "The detector was calibrated by comparing the measurements."),
        _hit(6, "pulse", "The receiver used a sampling rate of 40 % for comparison."),
    ]
    scores = [[3, 0, 0], [6, 1, 0], [0, 12, 0], [0, 0, 8], [21, 0, 0], [0, 3, 13]]
    return hits, scores


def test_another_paper_repeating_the_topic_does_not_cancel_the_search_inside_the_named_source():
    prompt = "Why does the acoustic imaging tutorial require additional measurements for Walsh patterns? What voltage does the receiver use?"
    rows = [
        _hit(1, "background", "Imaging patterns require additional measurements for acoustic imaging."),
        _hit(2, "tutorial", "Acoustic imaging tutorial with Walsh patterns"),
        _hit(3, "tutorial", "The Walsh patterns require twice the number of measurements."),
    ]
    frequencies = [Counter(tokenize(row["text"])) for row in rows]
    idf = {term: 1.0 for freq in frequencies for term in freq}
    extra, hints = PaperPostings(rows).expand(
        question_parts(prompt), rows[:2], [0, 1], 6, chunks=rows, frequencies=frequencies, idf=idf,
    )
    assert hints[0]["tutorial.md"] > hints[0]["background.md"]
    assert [h["id"] for h in extra] == ["3"]


def test_better_measurement_from_the_referenced_experiment_can_replace_a_provisional_answer():
    hits, scores = _ranking_case()
    original = deepcopy(hits)
    parts = question_parts(_QUERY)
    order = list(range(6))
    assert linked_measurements(parts, hits, order) == {2: "pulse.md"}
    result = reorder(parts, hits, scores, order, 4, {})
    assert result[0] == 0 and set(result[:4]) == {0, 2, 4, 5}
    assert hits == original and order == list(range(6))
    assert not linked_measurements(parts, hits, [0, 1, 3, 4, 5])
    slots = {"pulse.md": (1, 1), "setup.md": (0, 2), "speech.md": (2, 1)}
    scoped = reorder(parts, hits, scores, order, 4, slots)
    assert 3 in scoped[:4] and 5 not in scoped[:4]


@pytest.mark.parametrize("replacement", ["another receiver", "that transmitter", "a second receiver", "that Beta receiver"])
def test_distinct_or_unlinked_experiments_keep_their_reservations(replacement):
    hits, scores = _ranking_case()
    parts = question_parts(_QUERY.replace("that receiver", replacement))
    order = list(range(6))
    assert not linked_measurements(parts, hits, order)
    assert set(reorder(parts, hits, scores, order, 4, {})[:4]) == {0, 2, 3, 4}


def test_ambiguous_or_unavailable_method_hit_cannot_supply_a_source_preference():
    hits, _ = _ranking_case()
    order = list(range(6))
    parts = question_parts(_QUERY)
    hits[1] = _hit(2, "setup", _METHOD)
    assert not linked_measurements(parts, hits, order)
    hits[1]["meta"]["evidence_ready"] = False
    assert linked_measurements(parts, hits, order) == {2: "pulse.md"}
    hits[2]["meta"]["evidence_ready"] = False
    assert not linked_measurements(parts, hits, order)
    hits[2] = _hit(3, "pulse", "A receiver was present.")
    assert not linked_measurements(parts, hits, order)


@pytest.mark.parametrize("target,answer,wrong", [
    ("采样率是多少", "The sampling rate was 5 kHz.", "The sampling rate varied. Frame rate was 12 fps."),
    ("What was the frame rate", "帧率为 35 fps。", "Frame rate and sampling rate of 20 kHz."),
    ("What was the bitrate", "The bit rate was 8 Mbps.", "The bit error rate was 12 %."),
    ("比特率是多少", "码率为 128 kbps。", "误码率为 2%。"),
])
def test_rate_value_stays_attached_to_the_requested_quantity(target, answer, wrong):
    part = question_parts(_TOPIC + " " + target + "?")[-1]
    fields = requested_fields(part)
    assert len(fields) == 1 and part.asks_for_value
    assert field_value(fields, answer) and parameter_support(fields, answer) == 1
    assert not field_value(fields, wrong) and parameter_support(fields, wrong) == 0
    assert not requested_fields(question_parts(_TOPIC + " 误码率是多少？")[-1])
