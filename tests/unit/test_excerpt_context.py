from __future__ import annotations

import copy

import pytest

from kb.agent.local_passage import prepare_local_passages
from kb.agent.tools import _extract_readable_evidence_sentence
from kb.evidence_precision import cited_passage
from kb.excerpt_boundaries import displayed_excerpt


def _pick(question: str, source: str, start=4, end=4) -> dict:
    hit = {"id": "example", "text": source, "meta": {
        "source_path": "example.md", "page_start": start, "page_end": end,
    }}
    original = copy.deepcopy(hit)
    selected, = prepare_local_passages([hit], question, [], [])
    assert hit == original
    assert cited_passage(selected) in source
    return selected


def test_a_deictic_follow_up_carries_the_actual_operation_not_just_the_method_name():
    q = "How does memory usage vary with sample length? How are gradients computed by the implicit solver?"
    aside = "Storing every operation comes at a high memory cost."
    setup = "We compute gradients with the implicit solver introduced in the previous section."
    operation = "This approach obtains gradients by running a second system in reverse."
    source = f"{aside} {setup} {operation} An alternative approach stores the full history."
    hit = _pick(q, source)
    quote = cited_passage(hit)
    assert setup + " " + operation in quote
    assert "second system in reverse" in _extract_readable_evidence_sentence(hit)
    assert "alternative approach" not in quote


def test_pretraining_duration_precedes_the_leading_schedule_and_auxiliary_setting():
    query = ("How long were pre-training and fine-tuning? "
             "How long was the added wind model trained and what schedule was used?")
    full = ("The backbone is pre-trained with a cosine learning-rate schedule for 55 epochs. "
            "Following the pre-training, it is fine-tuned for a further 13 epochs using a cosine schedule. "
            "The wind model is then added and trained for 7 epochs using a cosine learning rate schedule.")
    hit = _pick(query, full)
    assert cited_passage(hit) == full
    assert displayed_excerpt(full, hit["meta"]) == full


def _phases():
    return [
        "The first phase included 125 gradient updates on the main training data, using one refinement step "
        "and increasing the learning rate from zero to the initial reference value.",
        "The second phase used another 400 gradient updates at the same resolution, still with one refinement "
        "step, but using an exponential decay for the learning rate.",
        "The third phase used 200 gradient updates with a fixed learning rate, increasing the refinement steps "
        "from 2 to 9 by adding one extra step at intervals of 25 updates.",
    ]


_PHASE_QUERY = "第一阶段做多少次 gradient updates？第二阶段学习率如何衰减？第三阶段 refinement steps 如何增加？"


def test_requested_ordered_phases_reopen_as_a_single_unabridged_quote():
    src = " ".join(_phases())
    assert 480 < len(src) < 640
    hit = _pick(_PHASE_QUERY, src)
    assert cited_passage(hit) == src
    assert displayed_excerpt(src, hit["meta"]) == src
    assert _extract_readable_evidence_sentence(hit) == src.rstrip(".")
    assert len(_extract_readable_evidence_sentence(hit, max_chars=140)) <= 141
    assert not displayed_excerpt(src, {**hit["meta"], "page_end": 5})


@pytest.mark.parametrize("barrier", [
    "\n\n", "\n## Control group\n", "\n<!-- kb_page: 5 -->\n", " However, this experiment was invalidated. ",
])
def test_no_automatic_three_phase_expansion_across_an_interruption(barrier):
    a, b, c = _phases()
    hit = _pick(_PHASE_QUERY, a + barrier + b + " " + c)
    quote = cited_passage(hit)
    assert a not in quote or c not in quote


def test_sequence_requires_requested_distinct_stages_and_the_original_physical_page():
    a, b, c = _phases()
    source = " ".join([a, b, c])
    for query, text, pages in (
        (_PHASE_QUERY, source, (4, 5)), (_PHASE_QUERY, source, (None, None)),
        ("How many updates? Which learning rate was used?", source, (4, 4)),
        (_PHASE_QUERY, " ".join([a, c, b]), (4, 4)),
        (_PHASE_QUERY, source.replace("second phase", "first phase"), (4, 4)),
    ):
        assert len(cited_passage(_pick(query, text, *pages))) <= 480
    # A copied flag cannot promote an unrelated long sentence or an elided passage.
    bad = source.replace("third phase", "other cohort")
    meta = {**_pick(_PHASE_QUERY, source)["meta"], "local_evidence_excerpt": bad}
    assert not displayed_excerpt(bad, meta)
    assert not displayed_excerpt(source, {**meta, "local_evidence_excerpt": source,
                                          "local_excerpt_gaps": [[len(a), len(a) + len(b) + 2]]})


def test_image_dimensions_stay_with_the_referencing_minibatch():
    q = "What crop size and minibatch did the codec use? What optimizer and learning rate were used?"
    source = ("Randomly placed 192×144 pixel crops were extracted. "
              "Minibatches of 12 of these crops were used for optimization with Adam and a learning rate of 0.01.")
    assert cited_passage(_pick(q, source)) == source


def test_a_matching_author_block_does_not_override_the_abstract_result():
    q = "How does memory scale with depth in Sparse Linear Integrators? How are gradients computed?"
    expected = "These variable-depth models require constant memory and adapt to the data."
    text = "Sparse Linear Integrators\nJanet P. Smith, David H. Pilgrim\nUniversity of Atlantis\nAbstract\n" + expected
    assert "constant memory" in cited_passage(_pick(q, text))


@pytest.mark.parametrize("block", [
    "![Figure 8](./assets/figure_8.png)", "# Experimental results", "$$\na = 7 \\tag{9}\n$$",
    "~~~\nDetector latency reached 97 ms.\n~~~", "<!-- notes\nDetector latency reached 97 ms. -->",
    "<table>\n<tr><td>Detector latency reached 97 ms.</td></tr>\n</table>",
    "\\theta_{t} = 55\n$$", "arXiv:1234.56789v4 [cs.CV] 20 Jun 2024",
])
def test_figure_or_equation_delimiter_does_not_swallow_the_following_prose(block):
    question = "How long is the detector latency? What is the sensor sampling frequency?"
    first = "We measured the sensor sampling frequency at 22 kHz."
    last = "Detector latency was measured at 41 ms."
    source = f"{first}\n{block}\n{last}"
    from kb.agent.excerpt_context import prose_ranges

    pieces = [source[a:b].strip() for a, b in prose_ranges(source)]
    assert last in pieces
    assert not any("97 ms" in piece for piece in pieces)
    quote = cited_passage(_pick(question, source))
    assert quote in {first, last}


def test_chinese_dimension_uses_the_assignment_for_the_requested_dimension():
    q = "实验使用哪种优化器训练了多少个 epochs？二维问题的通道宽度是多少？"
    setup = "We use Adam to train for 45 epochs."
    size = "We use W = 24 for the 2-D problem."
    assert cited_passage(_pick(q, setup + " " + size)) == setup + " " + size
    other = size.replace("2-D", "3-D")
    assert other not in cited_passage(_pick(q, setup + " " + other))


def test_named_range_requires_the_same_clause_and_an_associated_unit():
    import re

    from kb.agent.excerpt_context import named_range

    units = [re.compile(r"\d\s*Hz\b")]
    assert named_range("The Delta detector was calibrated at 32–48 Hz.", ("delta",), units)
    for unrelated in ("Delta was disabled, whereas Echo used 32–48 Hz.", "Delta operated at 32–48 mA.",
                      "Delta2 used 32–48 Hz.", "Delta measured 42 Hz in 10–15 sessions.",
                      "Delta used 32–48 mV at 90 Hz.", "Delta failed and Echo used 32–48 Hz."):
        assert not named_range(unrelated, ("delta",), units)


def test_detached_table_cells_and_plot_ticks_cannot_outrank_the_narrative_in_prose():
    from kb.agent.excerpt_context import detached_cells, title_or_ticks

    assert detached_cells("First 0.35% 1.40 M - - Another")
    assert not detached_cells("Our model had a 0.35% error and 1.40 M parameters.")
    assert title_or_ticks("Temperature plot\n1\n2\n3\n4\n5\nTime")
    assert title_or_ticks("41st Conference on Machine Intelligence, 2025.")
    assert not title_or_ticks("The conference reviewed the 2025 field results.")


@pytest.mark.parametrize("qualifier", ["corrected", "withdrawn", "retracted", "superseded", "amended"])
def test_later_corrections_are_never_hidden_by_an_ellipsis(qualifier):
    from kb.excerpt_boundaries import safe_gap

    assert not safe_gap(f"The original measurements were {qualifier} by the authors.")


def test_next_bold_caption_does_not_extend_the_previous_panel():
    question = "What is the prediction error of the baselines? How many observations are shown for each model?"
    left = "The baseline prediction error on the validation set is 1.3 percent."
    right = "**Table 7.** Number of observations per model: 12, 23 and 34."
    source = left + "\n" + right
    assert cited_passage(_pick(question, source)) in (left, right)
    forged = {"local_evidence_excerpt": source, "page_start": 2, "page_end": 2, "local_excerpt_joined": True}
    assert not displayed_excerpt(source, forged)
    assert cited_passage(_pick(question, right)) == right


def test_numbered_math_cannot_be_clipped_into_a_prose_answer_or_omitted_between_claims():
    from kb.excerpt_boundaries import safe_gap

    math = "$p_{i}=f(x_{i})$\n(12b)"
    assert not safe_gap("\n" + math + "\n")
    assert safe_gap(" We evaluated $p_{i}$ in the appendix. ")
    text = "We estimate the prior using\n" + math + "\nand the data. The prior was estimated using 800 images."
    q = "How was the prior estimated? How many images did the authors use?"
    assert cited_passage(_pick(q, text)) == "The prior was estimated using 800 images."


def test_stacked_chart_labels_cannot_supply_missing_measurements():
    from kb.agent.excerpt_context import title_or_ticks

    legend = "ModelB, 6 hours ModelB, 8 hours\nModelB, 1 day ModelB, 2 days\nModelB, 7 days Control"
    assert title_or_ticks(legend)
    assert not title_or_ticks("ModelB, 6 hours after fitting, was used.\nModelB, 1 day after training, was tested.")
    intro = "ModelB was fitted with observations from a network of 44 stations."
    quote = cited_passage(_pick("How was ModelB fitted? How many days were observed?", intro + "\n" + legend))
    assert quote == intro


def test_a_detached_note_after_the_previous_stop_does_not_become_a_measurement():
    from kb.agent.excerpt_context import prose_ranges

    statement = "Our best configuration used 18 channels."
    text = "A correction was applied. 2\n" + statement
    assert [text[a:b] for a, b in prose_ranges(text)] == ["A correction was applied.", statement]
    for prefix in ("", "Under the assumption\n", "Earlier data.\n", "Within the range "):
        source = prefix + "2\nhours of sampling were required for each test."
        assert any("2\nhours" in source[a:b] for a, b in prose_ranges(source))


def test_split_panel_reference_is_still_prose_but_a_new_caption_is_a_boundary():
    from kb.excerpt_boundaries import BLOCK_BOUNDARY

    prefix = "Panel (b) was corrected after review.\n"
    assert not BLOCK_BOUNDARY.search(prefix + "**Figure 7.** b shows how the error varies over time.")
    assert BLOCK_BOUNDARY.search(prefix + "**Figure 8.** Error by epoch for the second experiment.")
    assert BLOCK_BOUNDARY.search(prefix + "**Table 8.** b shows a different evaluation.")


@pytest.mark.parametrize("distractor", [
    "The encoder controls the rate-distortion tradeoff.",
    "Different settings yield different bit rates.",
    "We also recorded the frame rate at 25 Hz.",
])
def test_other_rate_does_not_supply_the_missing_learning_schedule(distractor):
    q = "How were the image patches sampled? Which optimizer and learning rate were used?"
    sentence = "We sampled random image patches from each photograph."
    assert cited_passage(_pick(q, sentence + " " + distractor)) == sentence
    actual = "Training began at a learning rate of 0.002."
    assert actual in cited_passage(_pick(q, sentence + " " + actual))


@pytest.mark.parametrize("label", ["Fig. 8.", "**Figure S8:**", "Figure 8a:", "图 8："])
def test_requested_illustration_preserves_its_label_and_caption(label):
    q = "How does the sensor report measurement uncertainty? How is salinity at low tide illustrated?"
    caption = f"{label} Sea surface salinity measured at low tide with the two instruments."
    text = f"42\n{caption}\nThe sensor does not report measurement uncertainty in cold waters."
    hit = _pick(q, text)
    assert cited_passage(hit) == caption
    assert _extract_readable_evidence_sentence(hit).startswith(label)
    assert cited_passage(_pick(q, text, end=5)) != caption


def test_caption_must_supply_its_own_specific_terms_in_prose():
    from kb.agent.excerpt_context import caption_request, caption_window
    from kb.evidence_questions import question_parts

    q = "How does the sensor report measurement uncertainty? How is salinity at low tide illustrated?"
    terms = caption_request(question_parts(q))
    caption = "Fig. 5. The transect records salinity at low tide."
    assert not caption_request(question_parts(q.replace("illustrated", "measured")))
    assert not caption_request(question_parts(q.replace("illustrated", "depicted in Figure 7")))
    assert not caption_window(caption, {caption}, terms)
    for text in [
        "Fig. 5. The transect records salinity. Sampling occurred at low tide.",
        "We refer to Fig. 5. The transect records salinity at low tide.",
        "Fig. 5. The transect records salinity at low tide and",
        f"~~~\n{caption}\n~~~", f"$$\n{caption}\n$$", f"<!--\n{caption}\n-->",
        f"Fig. 5. {'Long ' * 70}salinity at low tide.",
    ]:
        assert not caption_window(text, set(), terms)


def test_illustration_question_in_chinese_keeps_the_original_caption():
    q = "如何设置温度补偿？图中如何展示河口流量与盐度的关系？"
    caption = "图 3：在涨潮和落潮时实测的河口流量与盐度对比。"
    assert cited_passage(_pick(q, caption + "\n通过校准后的温度传感器设置温度补偿。")) == caption


@pytest.mark.parametrize("prefix", [
    "Instrument response under changing illumination\nAnne Thomas, Example University\nABSTRACT\n",
    "Anne Thomas\n(Received 12 May 2021; revised 18 July 2021; accepted 20 August 2021)\n",
    "Methods\r\n",
    "摘要\n",
])
def test_skip_printed_header_without_moving_the_prose_evidence(prefix):
    sentence = "We recorded an instrument response of 43 mV over the test period."
    for query in ("How large was the instrument response? What was the test period?",
                  "What instrument response did the authors measure?", "文中 instrument response 是多少？"):
        hit = _pick(query, prefix + sentence)
        assert cited_passage(hit) == sentence
        assert not hit["meta"].get("excerpt_left_clipped") and not hit["meta"].get("excerpt_right_clipped")


def test_front_matter_and_literal_lookups_keep_the_publication_information():
    row = ("Instrument response\nAnne Thomas, Example University\nABSTRACT\n"
           "We recorded an instrument response of 43 mV over the test period.")
    q = "Who are the authors? Which university is mentioned in the affiliations?"
    assert "Anne Thomas" in cited_passage(_pick(q, row))
    match = prepare_local_passages(
        [{"text": row, "meta": {"source_path": "x.md", "page_start": 2, "page_end": 2}}],
        "Example University", [], [], exact_lookup=True,
    )
    assert "Example University" in cited_passage(match[0])


def test_ordinary_line_wrapping_never_turns_a_qualification_into_a_heading():
    from kb.agent.excerpt_context import after_heading

    for value in (
        "We do not use abstract\nMethods in this evaluation.",
        "All estimated responses were reported below the abstract\nMethods\nWe also include error bars.",
        "The coefficient was not measured in the\nabstract\nExample quoted here.",
        "Results\nof this procedure were not included.",
        "Methods\n8 12 25.7",
        "Results\nOnly a fragment",
        "University title\n<!-- kb_page: 2 -->\nAbstract\nWe discuss the boundary.",
    ):
        assert after_heading(value) == value
