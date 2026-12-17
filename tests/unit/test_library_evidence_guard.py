"""A repeated paper cannot replace the only visible answer to an independent question."""
from __future__ import annotations

from collections import Counter

import pytest

from kb.evidence_coverage import Excerpt, _adds_information, _library_follow_up, excerpt_cues, prioritize_coverage
from kb.evidence_questions import question_parts


def _inputs(texts, sources):
    hits = [{"text": text, "meta": {"source_path": src + ".md"}} for text, src in zip(texts, sources)]
    excerpts = {i: Excerpt(src, text, set(), set(), 0, False, (), False, False, False, frozenset())
                for i, (src, text) in enumerate(zip(sources, texts), 1)}
    return hits, excerpts


def test_repeating_the_first_answer_must_leave_a_match_for_the_second_question():
    prompt = "Which material formed the coating? What detector recorded the temperature?"
    texts = [
        "The coating protects the film from water.",
        "The material used for the coating was alumina.",
        "The temperature was recorded by an external detector.",
        "Our coating was not applied to all surfaces.",
        "A coating was formed by adding a layer of this material to the film.",
    ]
    parts = question_parts(prompt)
    hits, candidates = _inputs(texts, "ABCDA")
    cues = {i: excerpt_cues(parts, text) for i, text in enumerate(texts, 1)}
    assert cues[3][1].score and not any(cues[i][1].score for i in [1, 2, 4, 5])
    selected = list(enumerate(hits[:4], 1))
    _library_follow_up(parts, hits, selected, candidates, cues, Counter("ABCDA"), {2, 4})
    assert [i for i, _ in selected] == [1, 2, 3, 4]


def test_query_aligned_count_can_add_information_but_a_citation_number_cannot():
    parts = question_parts("How many stations were selected? What regions were covered?")
    peers = [excerpt_cues(parts, "We selected the stations using the survey results.")]
    for word, expected in [("17", True), ("[17]", False)]:
        option = excerpt_cues(parts, f"We selected {word} stations after the survey.")
        assert _adds_information(parts, option, peers) is expected


@pytest.mark.parametrize("intent, middle, show_extra", [
    ("Which datasets did the team evaluate?", "In the future we intend to evaluate the datasets.", False),
    ("Which datasets did the team evaluate?", "We evaluate the datasets in the lab.", True),
    ("Which datasets will the team evaluate in future work?", "In the future we intend to evaluate the datasets.", True),
])
def test_planned_evaluation_does_not_displace_an_existing_source_for_a_completed_test(intent, middle, show_extra):
    prompt = "What method detects incorrect readings? " + intent
    texts = [
        "The method uses measurements from the dataset.",
        "The sensor detects failures in the detector.",
        "We identified incorrect readings by cross-checking the channels.",
        middle,
        "Our method is robust to incorrect readings and sensor failures.",
    ]
    hits, candidates = _inputs(texts, "ABCAD")
    original = [(i, hits[i - 1]) for i in (1, 2, 3, 5)]
    result = original.copy()
    prioritize_coverage(prompt, hits, result, candidates, original=original, full_library=True)
    shown = {i for i, _ in result}
    assert len(shown) == 4 and {1, 2} <= shown
    assert (4 in shown) == show_extra
    if not show_extra:
        assert result == original


def test_other_papers_cannot_displace_the_only_preview_answering_two_measurements():
    parts = question_parts("How many scans per sample did they use? What was the total sampling rate?")
    texts = [
        "The scans lasted several days.", "We collected sample data.",
        "The sampling rate was reported.", "We tested the scans per sample procedure in a temperature chamber.",
        "We recorded 35 scans per sample. The total sampling rate was 120 Hz.",
    ]
    hits, candidates = _inputs(texts, "ABCAD")
    cues = {i: excerpt_cues(parts, text) for i, text in enumerate(texts, 1)}
    assert all(c.value for c in cues[5])
    result = [(i, hits[i - 1]) for i in (1, 2, 3, 5)]
    _library_follow_up(parts, hits, result, candidates, cues, Counter("ABCAD"), {2, 3})
    assert [i for i, _ in result] == [1, 2, 3, 5]


def test_keep_the_requested_dataset_list_when_a_repeated_paper_only_mentions_the_topic():
    prompt = "What tower depth did Atlas use? Which datasets were compared in the study?"
    texts = [
        "Atlas used a tower depth of 18 cm. The median sampling depth was 16 cm.",
        "We collected a dataset during the experiment.",
        "Atlas collaborators always reported a median sampling depth on the tower.",
        "The Delta Dataset is larger than both Redwood and Bayview.",
        "Atlas used a tower depth of 16 cm.",
    ]
    hits, candidates = _inputs(texts, "AAABA")
    result = list(enumerate(hits[:4], 1))
    prioritize_coverage(prompt, hits, result, candidates, original=result.copy(), full_library=True)
    assert 4 in {i for i, _ in result}


@pytest.mark.parametrize("change", ["", "missing", "subject", "condition", "measured", "different"])
def test_count_can_displace_a_single_unnamed_topic_term_from_the_same_paper(change):
    from dataclasses import replace

    from kb.evidence_coverage import _fill_missing_values

    parts = question_parts("Describe the Helix camera during validation. How many scans per sample were acquired?")
    texts = [
        "We deployed the Helix camera during validation.", "Image acquisition with this camera is convenient.",
        "The optical axis was aligned.", "We took 27 scans per sample.",
    ]
    hits, candidates = _inputs(texts, "AABA" if change != "different" else "AABC")
    selected = list(enumerate(hits[:3], 1))
    cues = {i: excerpt_cues(parts, text) for i, text in enumerate(texts, 1)}
    assert cues[4][1].value
    # A small margin over a background paragraph suffices only for a direct count.
    cues[2][0] = replace(cues[2][0], score=cues[4][1].score - 2)
    if change == "missing":
        cues[4][1] = replace(cues[4][1], sentence="We took scans of the sample.")
    if change == "measured":
        candidates[2] = replace(candidates[2], measured=True)
    lost = {"subject": "helix", "condition": "validation"}.get(change, "image")
    terms = {1: {"camera"}, 2: {"camera", lost}, 3: set(), 4: {"scan", "sample"}}
    _fill_missing_values(parts, hits, selected, candidates, cues, terms, full_library=False, settings_rows=set())
    assert (4 in {i for i, _ in selected}) == (not change)


@pytest.mark.parametrize("middle, keep", [
    ("The training data cover 2001 to 2012. Validation used 2013–2014. Testing used 2015–2016.", True),
    ("We used the training observations from 2001–2012. Validation and testing were conducted separately.", False),
])
def test_another_study_cannot_replace_the_only_statement_of_all_requested_periods(middle, keep):
    prompt = "Which years were used for training and validation? Which years were used for testing?"
    texts = [
        "Our method uses earlier observations.",
        "Training, validation and test splits are important.",
        middle,
        "We forecast the study area several years into the future.",
        "Our training observations cover 2001–2012. The validation and testing period ran from 2013 to 2016.",
    ]
    hits, candidates = _inputs(texts, "AABAA")
    result = list(enumerate(hits[:4], 1))
    prioritize_coverage(prompt, hits, result, candidates, original=result.copy(), full_library=True)
    assert (3 in {i for i, _ in result}) == keep


@pytest.mark.parametrize("change, covered", [
    ("none", True), ("different_source", False), ("other_page", False), ("no_page", False),
    ("missing_end", False), ("range", False), ("different_digit", False), ("additional_content", False),
])
def test_a_later_overlap_is_redundant_only_within_the_same_verified_page(change, covered):
    from kb.evidence_library_followup import _subsumed

    part = "the phase response was recorded at 540 Hz."
    hits, items = _inputs(["With the final amplifier, " + part, part], "AB" if change == "different_source" else "AA")
    for h in hits:
        h["meta"].update(page_start=5, page_end=5)
    if change == "other_page":
        hits[1]["meta"].update(page_start=6, page_end=6)
    elif change == "no_page":
        for h in hits:
            h["meta"].update(page_start=None, page_end=None)
    elif change == "missing_end":
        hits[0]["meta"].pop("page_end")
    elif change == "range":
        hits[1]["meta"]["page_end"] = 6
    elif change in {"different_digit", "additional_content"}:
        from dataclasses import replace
        other = part.replace("540", "541") if change == "different_digit" else part + " We corrected for drift."
        items[2] = replace(items[2], quote=other)
    assert _subsumed(2, {1}, items, hits) is covered


@pytest.mark.parametrize("link, actual", [
    (" In our analysis we use different coatings for each trial.", True),
    (" In our study we plan to use other coatings.", False),
    (" We use a separate layer instead of coatings.", False),
    (" We use two sensors to measure thickness.", False),
    (" We did not use such coatings.", False),
    ("\n\nWe use different coatings.", False),
    (" […] We use different coatings.", False),
    (" We use auxiliary measurements, and other authors used different coatings.", False),
])
def test_explicit_choices_link_the_requested_object_to_its_immediate_context(link, actual):
    from dataclasses import replace
    from kb.evidence_library_followup import _choice_in_context

    query = "How was Orchid tested? Which coatings prevent corrosion?"
    quote = "Several alternatives exist for preventing corrosion." + link
    _, rows = _inputs([quote], "A")
    offered = replace(rows[1], terms={"coating", "corrosion"})
    assert _choice_in_context(question_parts(query), offered, []) is actual
    assert not _choice_in_context(question_parts(query), offered, [offered])
    assert not _choice_in_context(question_parts(query.replace("Orchid", "the sample")), offered, [])


@pytest.mark.parametrize("change", [
    "context", "unrelated", "negative", "missing_assignment", "other_subject", "requested_value", "comparison",
])
def test_keep_context_for_the_stated_experiment_when_only_generic_words_match(change):
    from dataclasses import replace
    from kb.evidence_library_followup import _setting_subject

    question = "What batch size did the sparse encoders use? What learning rate and batch size were used after tuning?"
    if change == "comparison":
        question = question.replace("What batch size", "Compare what batch size")
    parts = question_parts(question)
    text = "The sparse encoders used batch size 16 and a learning rate of 0.01."
    if change == "missing_assignment":
        text = "The sparse encoders used batch size 16."
    other = "A sparse array of size 17 contains several values."
    if change == "negative":
        other = "A sparse array of size 17 is not used."
    _, items = _inputs([text, other, "Each sparse input encoder maps the signal to a vector."], "ABA")
    head = replace(items[1], terms={"sparse", "encoder", "size", "batch"}, pairs={("sparse", "encoder")})
    outside = replace(items[2], terms={"sparse", "size"}, measured=change == "requested_value")
    extra = replace(items[3], terms={"sparse", "encoder"})
    if change == "other_subject":
        extra = replace(extra, quote="Each sparse input is mapped to an independent encoder.")
    if change == "unrelated":
        extra = replace(extra, terms={"decoder"})
    assert _setting_subject(parts, outside, extra, [head, items[1], items[3]]) == (change == "context")
