"""Parameter and paper discrimination with independent sources and repeated chunk IDs."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from kb.evidence_fields import parameter_support, requested_fields
from kb.evidence_priorities import focused_candidates, passage_features, regional_scores, reorder
from kb.evidence_questions import question_parts
from kb.evidence_source_focus import _missing
from kb.product_query_policy import candidate_identity
from kb.retriever import BM25Retriever


def _hit(source, index, text, *, ready=True):
    return {
        "id": f"{source}/{index}", "text": text, "score": 1 / (1 + index),
        "meta": {"source_path": f"{source}.md", "chunk_id": str(index),
                 "page_start": index + 1, "page_end": index + 1, "evidence_ready": ready},
    }


def test_named_phases_lift_their_own_assignments_and_do_not_borrow_other_values():
    first, second = question_parts("What was the learning rate during pre-training? "
                                   "What batch size was used for fine-tuning?")
    assert parameter_support(requested_fields(first), "learning rate = 0.003") == 1
    assert not parameter_support(requested_fields(second), "learning rate = 0.003")
    rows = [
        _hit("p", 0, "For fine-tuning, the learning rate was 0.003 and the batch size was 12."),
        _hit("p", 1, "For pre-training, the learning rate was 0.002 and the batch size was 40."),
        _hit("p", 2, "A new learning rate was discussed. The batch size also changed."),
        _hit("p", 3, "For pre-training, the learning rate was 0.004.", ready=False),
    ]
    scores = regional_scores([first, second], rows, [{}, {}])
    assert scores[1][0] > scores[0][0] > scores[2][0]
    assert scores[0][1] > scores[1][1] > scores[2][1]
    assert scores[3] == [0, 0]


def test_ambiguous_equipment_names_do_not_promote_a_paper_that_only_defines_the_abbreviation():
    parts = question_parts("What was the PWM switching frequency? What is the detector latency?")
    rows = [_hit(s, 0, "The PWM switching frequency was 10 kHz.") for s in ("a", "b")]
    assert regional_scores(parts, rows, [{"a.md": 5, "b.md": 4}, {}])[0][0] > regional_scores(
        parts, rows, [{}, {}],
    )[0][0]
    tied = regional_scores(parts, rows, [{"a.md": 6, "other.md": 6}, {}])
    assert tied[0] == tied[1]


def test_local_follow_up_respects_ready_state_source_identity_and_budget():
    rows = [
        _hit("atlas", 0, "A new detector. The proposed design is called Atlas."),
        *[_hit("atlas", i, f"We analyze detector alignment, test {i}.") for i in range(1, 12)],
        _hit("atlas", 12, "For pre-training, the learning rate was set to 0.003 and weight decay was 0.05."),
        _hit("atlas", 13, "During pre-training, the learning rate was 0.08.", ready=False),
        _hit("_tmp_upload", 12, "Atlas learning rate during pre-training = 6.3"),
        _hit("other", 12, "A separate test of the optics."),
    ]
    before = deepcopy(rows)
    query = "How did Atlas align the detector? What learning rate and weight decay were used for pre-training?"
    index = BM25Retriever(rows)
    parts = question_parts(query)
    pool = [*rows[:6], rows[-1]]
    order = list(range(len(pool)))
    extra, _ = index.paper_candidates(parts, pool, order, 4)
    assert len(extra) <= 12 and {candidate_identity(h) for h in extra} >= {("atlas.md", "12")}
    assert all(h["meta"]["evidence_ready"] and "_tmp" not in h["id"] for h in extra)
    hits, scores, ranked = focused_candidates(query, index, pool, [h["score"] for h in pool], order,
                                              top_k=4, slots={})
    assert ranked[0] == 0 and any(hits[i]["id"] == "atlas/12" for i in ranked[:4])
    assert len(set(ranked)) == len(ranked) == len(hits)
    assert scores == [h["score"] for h in hits]
    for h in extra:
        h["meta"]["note"] = "private"
    assert rows == before
    # These are all the rows present in the second index. No fallback to the previous one.
    scoped = BM25Retriever(rows[:10])
    again, _ = scoped.paper_candidates(parts, pool[:6], order[:6], 4)
    assert all(h["id"] != "atlas/12" for h in again)
    assert not _missing(question_parts("Where is the focal plane? Where is the camera sensor?")[0],
                        [{"focal", "plane"}])


def test_bounded_reordering_keeps_the_lead_the_last_identifier_and_the_per_paper_quota():
    parts = question_parts("How is station RX320 calibrated? How large is the calibration sample?")
    rows = [
        _hit("a", 0, "The lead result."), _hit("b", 0, "Related material."),
        _hit("a", 1, "Station RX320 is installed here."), _hit("b", 1, "Support."),
        _hit("a", 2, "A calibration sample of 40 sensors was selected."),
        _hit("b", 2, "The procedure used for calibration."),
    ]
    slots = {"a.md": (0, 2), "b.md": (1, 2)}
    values = [[5, 0], [0, 0], [2, 0], [1, 1], [0, 14], [8, 0]]
    ranked = reorder(parts, rows, values, list(range(len(rows))), 4, slots)
    assert ranked[0] == 0 and [i for i in ranked if i % 2 == 0][:2] == [0, 2]
    assert 5 in [i for i in ranked if i % 2 == 1][:2]


def test_reused_index_shares_only_bounded_source_features_across_threads():
    channel = BM25Retriever([_hit("a", n, f"Sensor guide, sample {n}") for n in range(640)])
    with ThreadPoolExecutor(max_workers=4) as pool:
        texts = [h["text"] for h in channel._chunks]
        a = list(pool.map(channel.passage_features, texts))
        assert a == list(pool.map(channel.passage_features, texts))
    assert 0 < channel.passage_features.cache_info().currsize <= 256


def test_reranking_preserves_a_short_conditioned_followup_in_the_same_source():
    parts = question_parts("Which detector was used? Which statistics were recorded during validation?")
    rows = [
        _hit("primary", 1, "A detector was used to obtain the baseline."),
        _hit("survey", 2, "Aggregate statistics were recorded during validation."),
        _hit("primary", 3, "We report statistics. All samples were recorded during validation."),
        _hit("survey", 4, "We tested another detector with a different calibration."),
    ]
    values = [[4, 0], [1, 5], [0, 1], [12, 0]]
    order = reorder(parts, rows, values, [0, 1, 2, 3], 3, {})
    assert order[:3] == [0, 1, 2]
    rows[2]["text"] = "This unrelated sample was recorded."
    assert 3 in reorder(parts, rows, values, [0, 1, 2, 3], 3, {})[:3]


def test_adjacent_source_feature_reuse_keeps_reference_and_word_boundaries():
    text = "During the warm\n\nup we tested the meter. The pulse rate was 25 MHz. Figure 7 shows the setup."
    features = dict(passage_features(text))
    assert "warmup" in features["During the warm up we tested the meter."]
    assert "25" in features["up we tested the meter. The pulse rate was 25 MHz."]
    assert "7" not in features["The pulse rate was 25 MHz.   shows the setup."]
    assert not any("table" in tokens and "10" in tokens
                   for _, tokens in passage_features("The previous Table.\n\n10 contains more measurements."))
