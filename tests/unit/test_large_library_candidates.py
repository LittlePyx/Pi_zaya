"""Cross-paper interference must not widen the scope or change the citation budget."""
from __future__ import annotations

from copy import deepcopy

import pytest

from kb.evidence_priorities import focused_candidates, regional_scores, reorder
from kb.evidence_questions import question_parts
from kb.product_query_policy import candidate_identity
from kb.retriever import BM25Retriever


def _row(paper, text, n=1, **meta):
    return {
        "id": f"{paper}/{n}", "text": text,
        "meta": {"source_path": f"{paper}.md", "chunk_id": str(n), "page_start": n, **meta},
    }


def test_definition_can_compete_when_many_introductions_repeat_the_name():
    pool = [_row(f"paper-{i}", f"Solstice receiver alignment technique used in field survey {i}.")
            for i in range(32)]
    rows = pool + [
        _row("owner", "We propose a new optical receiver called Solstice."),
        _row("owner", "The sampling frequency of the optical receiver was set to 6 MHz.", 2),
        _row("owner", "The optical receiver sampling frequency was 42 MHz.", 3, evidence_ready=False),
        _row("_tmp_upload", "Our optical receiver is called Solstice. The frequency was 60 MHz."),
    ]
    before = deepcopy(rows)
    query = "How does Solstice correct alignment? What is the sampling frequency of the optical receiver?"
    index = BM25Retriever(rows)
    order = list(range(len(pool)))
    hits, scores, ranked = focused_candidates(
        query, index, pool, [1.0] * len(pool), order, top_k=6, slots={},
    )
    assert ranked[0] == 0
    assert ("owner.md", "2") in {candidate_identity(hits[i]) for i in ranked[:6]}
    assert len(hits) == len(scores) == len(set(ranked)) == len(ranked)
    assert all(hits[i]["meta"].get("evidence_ready", True) for i in ranked)
    assert all("_tmp" not in hits[i]["id"] for i in ranked)
    assert rows == before

    scoped = BM25Retriever(pool)
    extra, _ = scoped.paper_candidates(question_parts(query), pool, order, 6)
    assert extra == []


def test_do_not_bind_a_follow_up_to_a_different_named_experiment():
    pool = [
        _row("one", "The receiver is called Solstice."),
        _row("two", "Rainfall detection and water levels"),
        _row("three", "Maple transmitter design for the same network"),
    ]
    index = BM25Retriever(pool)
    for follow_up in ("What was the Maple transmission rate?", "What rainfall detection threshold was used?",
                      "How did another paper compare receivers?"):
        parts = question_parts("How does Solstice correct alignment? " + follow_up)
        _, (first, second) = index.paper_candidates(parts, pool, [0, 1, 2], 6)
        assert first["one.md"] >= 6 and second["one.md"] < 6


def test_chinese_genre_is_a_hint_only_when_the_opening_supports_it():
    pool = [_row(f"source{i}", "Model training relies on adjusting the input size.") for i in range(26)]
    index = BM25Retriever([*pool, _row("manual", "A practical tutorial on optical instruments"),
                           _row("manual", "The detector integration time was 2 ms.", 2)])
    parts = question_parts("教程里的 detector 校准方法是什么？integration time 是多少？")
    extra, hints = index.paper_candidates(parts, pool, list(range(len(pool))), 6)
    assert hints[0]["manual.md"] >= 6
    assert ("manual.md", "2") in {candidate_identity(h) for h in extra}


def test_assignment_without_a_repeated_subject_beats_a_different_identifier():
    parts = question_parts("For RD4821 how far was the target? How long did the observation take?")
    rows = [_row("a", "The estimated distance was 51 km."),
            _row("b", "For RD7711 the estimated distance was 17 km.")]
    scores = regional_scores(parts, rows, [{}, {}])
    assert scores[0][0] > scores[1][0] > 0


def test_require_a_clear_source_before_replacing_the_last_literal_setting():
    parts = question_parts("How does the receiver work? What was the RF sampling rate during training?")
    rows = [_row("a", "Calibration."), _row("b", "The receiver uses averaging."),
            _row("c", "RF sampling rate during training was 23 Hz."),
            _row("b", "RF sampling rate during training was 37 Hz.")]
    values = [[5, 0], [9, 0], [0, 7], [0, 14]]
    order = list(range(4))
    hints = [{"b.md": 6}, {"b.md": 6, "c.md": 6}]
    assert reorder(parts, rows, values, order, 3, {}, hints=hints) == order
    hints[1]["b.md"] = 8
    assert reorder(parts, rows, values, order, 3, {}, hints=hints)[:3] == [0, 1, 3]
    slots = {"a.md": (1, 1), "b.md": (2, 1), "c.md": (3, 1)}
    assert reorder(parts, rows, values, order, 3, slots, hints=hints) == order


def test_more_unrelated_mentions_do_not_outvote_a_claim_in_the_correct_paper():
    mentions = [_row(f"mention-{i}", "Previous studies of Solstice achieved high signal strength.")
                for i in range(36)]
    rows = [_row("source", "We introduce a new receiver called Solstice."),
            _row("source", "The sampling frequency is 13 kHz.", 2), *mentions]
    parts = question_parts("What is the Solstice method? What was its sampling frequency?")
    index = BM25Retriever(rows)
    for order in (mentions, mentions[::-1]):
        _, hints = index.paper_candidates(parts, order, list(range(len(order))), 6)
        assert all(hint["source.md"] > max(v for k, v in hint.items() if k != "source.md") for hint in hints)


def test_method_comparison_can_replace_a_score_table_but_only_from_the_same_paper():
    table = _row("a", "Comet Prism 13 17 12 14 19 6 73 72 44 26 60 49")
    claim = "To exploit differences in the Prism objective, we introduce a new loss function called Comet."
    caption = "Comet and Prism are labels in the following figure. We design a new camera for near-field imaging."
    rows = [_row("lead", "The test score was 93."), table, _row("b", "The speed was 8 m/s."),
            _row("c", claim, 2), _row("a", caption, 3), _row("a", claim, 4, evidence_ready=False),
            _row("a", claim, 2)]
    index = BM25Retriever(rows)
    for question, expected in [("Compare Prism and Comet.", "a/2"),
                               ("Compare Prism and Comet scores.", "a/1")]:
        query = question + " What test score was reported?"
        hits, _, ranked = focused_candidates(query, index, rows, [1.0] * len(rows), list(range(len(rows))),
                                              top_k=3, slots={})
        assert expected in [hits[i]["id"] for i in ranked[:3]]


def test_partial_title_word_cannot_take_the_follow_up_slots_from_a_compound_subject():
    prompt = "Where was Quartz Ridge surveyed? Which altimeter did they use?"
    parts = question_parts(prompt)
    assert parts[0].names == parts[1].context == ("quartz", "ridge")
    pool = [_row("proper", "Topographic survey\nAt Quartz Ridge we completed the main transect.")]
    pool.extend(_row(f"noise{i}", "Quartz crystals and altimeter readings across 20 trials.") for i in range(6))
    rows = pool + [_row("proper", "We used a calibrated laser altimeter.", 2)]
    rows.extend(_row(f"noise{i}", "An altimeter was used.", 2) for i in range(6))
    index = BM25Retriever(rows)
    added, hints = index.paper_candidates(parts, pool, list(range(len(pool))), 6)
    assert all(h["proper.md"] > h["noise1.md"] for h in hints)
    assert any(candidate_identity(row) == ("proper.md", "2") for row in added)

    query = "Compare Quartz with Ridge. Which altimeter did they use?"
    _, independent = index.paper_candidates(question_parts(query), pool, list(range(len(pool))), 6)
    assert independent[0]["noise1.md"] > 0


def test_a_named_winner_can_displace_a_fully_covered_high_scoring_repeat_only():
    parts = question_parts("How is Prism calibrated? What is the Comet receiver sampling frequency?")
    rows = [_row("lead", "Instrument calibration."),
            _row("a", "We report the sampling frequency for Prism calibration."),
            _row("a", "A second Prism calibration.", 2),
            _row("b", "The Comet receiver sampling frequency was 80 Hz.")]
    order = [0, 1, 2, 3]
    values = [[3, 2], [19, 8], [18, 7], [3, 18]]
    hints = [{"a.md": 8}, {"a.md": 1, "b.md": 7}]
    assert reorder(parts, rows, values, order, 3, {}, hints=hints) == [0, 1, 3, 2]
    assert reorder(parts, rows, values, order, 3, {}) == order
    tied = [hints[0], {"a.md": 7, "b.md": 7}]
    assert reorder(parts, rows, values, order, 3, {}, hints=tied) == order
    values[2][1] = 9
    assert reorder(parts, rows, values, order, 3, {}, hints=hints) == order
    values[2][1] = 7
    rows[2] = _row("c", "The same topic in an independent paper.")
    assert reorder(parts, rows, values, order, 3, {}, hints=hints) == order
    rows[2] = _row("a", "We calibrated Prism on EXP426.", 2)
    labeled = question_parts("How is Prism calibrated on EXP426? What is the Comet receiver sampling frequency?")
    assert reorder(labeled, rows, values, order, 3, {}, hints=hints) == order
    assert order == [0, 1, 2, 3]


def test_a_limit_must_be_stated_for_the_subject_before_beating_a_reference_or_other_number():
    from kb.evidence_questions import concepts, excerpt_words

    assert concepts(excerpt_words("class classes")) == ["class", "class"]
    queries = [
        ("What was the bound across detector classes?", [
            "Across detector classes this bound is 1 in 800 hours.",
            "Across detector classes the bound is [27].",
            "The bound across detector classes was not measured at 80 Hz.",
            "We studied detector classes. The bound is 2.",
        ]),
        ("探测器误差的上限是多少？", [
            "探测器误差上限为 7%。",
            "探测器误差上限见文献 [27]。",
            "探测器误差上限待核实，采用 50 组试验。",
        ]),
    ]
    for question, sentences in queries:
        parts = question_parts("Which system was tested? " + question)
        rows = [_row("site", s, i) for i, s in enumerate(sentences, 1)]
        scores = regional_scores(parts, rows, [{}, {}])
        assert scores[0][1] >= 7 and all(scores[0][1] > s[1] for s in scores[1:])


def test_supplemental_rounds_keep_an_explicit_count_and_all_three_papers():
    pool = [_row("camera", "A survey of image capture."),
            _row("camera", "This part discusses imaging.", 2),
            _row("optics", "Other experiments are also considered."),
            _row("review", "An interim report.")]
    rows = pool + [_row(paper, "The stencil pairs refer to the sampling rate and complementary pattern design. " * 2, n)
                   for paper in ("camera", "optics", "review") for n in range(3, 7)]
    target = _row("camera", "We recorded 45 complementary stencil pairs over the exposure.", 8)
    rows += [target] + [_row(f"noise-{i}", "An unrelated discussion.") for i in range(36)]
    parts = question_parts("How large is the aperture? How many complementary stencil pairs were used at the sampling rate?")
    original = deepcopy(rows)
    extra, hints = BM25Retriever(rows).paper_candidates(parts, pool, [0, 1, 2, 3], 3)
    assert not any(hints[1].values())
    assert [h["id"] for h in extra[:3]] == ["camera/8", "optics/3", "review/3"]
    assert len(extra) == 9 and rows == original
    for text in ("We identified complementary stencil pairs in 45 photos.",
                 "The complementary stencil pairs were investigated in [45]."):
        target["text"] = text
        extra, _ = BM25Retriever(rows).paper_candidates(parts, pool, [0, 1, 2, 3], 3)
        assert all(h["id"] != "camera/8" for h in extra)


@pytest.mark.parametrize("field", ["sampling rate", "sampling frequency"])
def test_an_implicit_numeric_question_follows_only_one_unambiguous_experiment(field):
    rows = [_row("case-" + str(i), f"{label} measured a {field} of 87 Hz.")
            for i, label in enumerate(("RX875", "RX815", "We"))]

    def rank(subject=""):
        query = f"What did the experiment RX875 measure? What {field} was used{subject}?"
        return [r[1] for r in regional_scores(question_parts(query), rows, [{}, {}])]

    first, second, neutral = rank()
    assert first > neutral > second
    first, second, neutral = rank(" for RX815")
    assert second > neutral > first
    for subject in (" by the other study", " by another paper", " in a separate study"):
        assert len(set(rank(subject))) == 1


def test_diversified_source_gets_a_paper_lookup_outside_the_raw_opening_window():
    query = "What frame size did the line scanner use? What was the acquisition rate?"
    lead = [_row(f"mention-{i}", "We analyzed frame size while training the encoder.") for i in range(32)]
    pool = [*lead, _row("camera", "A compact line scanner for microscopes")]
    rows = pool + [_row("camera", "The frame size was 80 by 90 at an acquisition rate of 5 Hz.", 2)]
    rows += [_row("camera", "The frame size was 4 by 9.", 3, evidence_ready=False)]
    parts = question_parts(query)
    index = BM25Retriever(rows)
    order = [0, 1, 2, len(lead), *range(3, len(lead))]
    extra, hints = index.paper_candidates(parts, pool, order, 6)
    assert all(len(group) <= 24 and "camera.md" in group for group in hints)
    assert hints[0]["camera.md"] > hints[0]["mention-1.md"]
    assert [h["id"] for h in extra] == ["camera/2"]


def test_origin_expansion_requires_a_complete_cue_in_mixed_queries():
    from kb.product_query_policy import deterministic_query_variants

    def expanded(query):
        return any("prior work existing method" in v for v in deterministic_query_variants(query))

    for query in ("Which resource limits were exceeded?", "Where was the original sample?",
                  "What is a hyperprior?", "Which tasks get priority?", "Do we need SourceNet?",
                  "How does the next frame use the previous frame?", "The prior time step had a gap.",
                  "Where did their data come from?", "Which samples come from the lake?",
                  "Where does this corpus come from? Was it crowdsourced?"):
        assert not expanded(query)
    for query in ("What were the sources?", "Prior work on imaging", "What previously failed?",
                  "该source用在哪里？", "这些数据的来源是什么？", "Where do the detectors come from?",
                  "What did previous studies find for this frame?", "How did previous work compare?",
                  "Does the data come from prior work?", "Where did the data come from? What was the source?"):
        assert expanded(query)


def test_lowercase_phrase_near_end_of_pool_uses_only_the_spare_openings():
    # A common background phrase in all openings cannot exhaust the
    # lookup before reaching the particular instrument in the question.
    pool = [_row(f"entry-{i}", "The frame size is often discussed here.") for i in range(39)]
    pool.append(_row("lab", "New report\nDesign details of the prism scanner"))
    rows = pool + [_row("lab", "We used a frame size of 42 and a frame rate of 81 Hz.", 8)]
    index = BM25Retriever(rows)
    parts = question_parts("What frame size did the prism scanner use? Which frame rate?")
    order = list(range(len(pool)))
    extra, hints = index.paper_candidates(parts, pool, order, 6)
    assert all(len(group) <= 36 and "lab.md" in group for group in hints)
    assert [h["id"] for h in extra] == ["lab/8"]
    extra, _ = index.paper_candidates(parts, pool[:-1], order[:-1], 6)
    assert not extra


@pytest.mark.parametrize("query,order", [
    ("Compare the prism scanner and Indigo daylight photometers. What was the gain of the former? "
     "How high was the resolution of the latter?", ("first", "second")),
    ("对比 prism scanner 和 Indigo daylight photometers。后者的分辨率是多少？前者的增益是多少？",
     ("second", "first")),
    ("Compare Alba and Gannet. Which sensor did the former use? What was the resolution of the latter?",
     ("first", "second")),
])
def test_two_clear_comparison_subjects_resolve_before_an_elliptical_reference(query, order):
    pool = [_row("other", "The Indigo daylight spectra of marine algae"),
            _row("first", "Alba, a prism scanner"),
            _row("second", "Gannet, a new family of Indigo daylight photometers")]
    parts = question_parts(query)
    assert len(parts) == 3 and not parts[1].context and not parts[2].context
    for rows in (pool, pool[::-1]):
        _, hints = BM25Retriever(rows).paper_candidates(parts, rows, list(range(3)), 6)
        for hint, expected in zip(hints[1:], order):
            assert [k for k, v in hint.items() if v >= 6] == [expected + ".md"]


@pytest.mark.parametrize("lead,follow,duplicate", [
    ("Compare prism scanner and Indigo daylight", "What was the gain of the former?", True),
    ("Compare prism scanner, cobalt arc and Indigo daylight", "What is the gain of the latter?", False),
    ("Compare prism scanner and a missing device", "Which sensor did the former use?", False),
    ("Compare prism scanner and Indigo daylight", "What about the former and the latter?", False),
    ("Compare prism scanner and Indigo daylight", "How does the latter differ from Zelan?", False),
    ("Compare prism scanner and Indigo daylight", "What was the gain in another study?", False),
])
def test_no_ordinal_binding_for_ambiguous_or_changed_comparisons(lead, follow, duplicate):
    pool = [_row("first", "The prism scanner"), _row("second", "Indigo daylight above the ocean")]
    if duplicate:
        pool.append(_row("other", "Indigo daylight in forests"))
    parts = question_parts(lead + ". " + follow)
    assert len(parts) == 2 and not parts[1].context
    _, hints = BM25Retriever(pool).paper_candidates(parts, pool, list(range(len(pool))), 6)
    assert max(hints[1].values()) < 6


def test_comparison_in_a_single_paper_does_not_claim_a_second_source():
    pool = [_row("both", "A prism scanner versus a daylight photometer"),
            _row("other", "We measured the exposure time.")]
    parts = question_parts("Compare the prism scanner and daylight photometer. What gain was used by the latter?")
    _, hints = BM25Retriever(pool).paper_candidates(parts, pool, [0, 1], 6)
    assert not any(hints[1].values())


def test_experiment_label_in_a_distant_appendix_does_not_boost_a_measurement():
    parts = question_parts("What did the experiment RX875 measure? What sampling rate was used?")
    plain = "We measured a sampling rate of 87 Hz."
    other = " An unrelated discussion of the laboratory follows. The setup is illustrated separately."
    rows = [_row("plain", plain),
            _row("match", "RX875 measured a sampling rate of 87 Hz."),
            _row("far", plain + other + " An appendix lists RX875."),
            _row("different", "RX815 measured a sampling rate of 87 Hz." + other + " An appendix lists RX875.")]
    neutral, same, distant, different = [scores[1] for scores in regional_scores(parts, rows, [{}, {}])]
    assert same > neutral == distant >= different


def test_an_identifier_next_to_a_different_measurement_does_not_relabel_it():
    parts = question_parts("How far away was RX721? Which instrument measured the distance?")
    line = "The distance was estimated at 32 Mpc."
    rows = [_row("same", "The distance to RX721 was estimated at 32 Mpc."),
            _row("separate", "RX721 was detected by both telescopes. " + line),
            _row("plain", line)]
    same, split, plain = [scores[0] for scores in regional_scores(parts, rows, [{}, {}])]
    assert same > split == plain > 0


@pytest.mark.parametrize("verb", ["divide it by 5", "reduce the learning rate", "halve it"])
def test_step_series_gives_more_support_for_a_rate_change_than_for_monitoring(verb):
    from kb.evidence_fields import detail_bonus

    part = question_parts("How large is a batch? 在哪些迭代步降低学习率？")[-1]
    common = frozenset({"iteration", "learning", "rate"})
    end = " at 12k and 15k iterations."
    prefix = "We start with a learning rate of 0.05, "
    assert detail_bonus(part, common, prefix + verb + end) == 6
    assert detail_bonus(part, common, prefix + "evaluate the drop in accuracy" + end) == 4
    assert detail_bonus(part, common, prefix + "divide the sample" + end) == 4
    assert detail_bonus(part, common, "We fix the learning rate. We divide it by 4" + end) == 4
