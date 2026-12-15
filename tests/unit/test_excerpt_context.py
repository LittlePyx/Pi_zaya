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
