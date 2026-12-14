"""Small, independent examples for compound question handling and preview selection."""
from __future__ import annotations

from copy import deepcopy

from kb.agent.tools import _fallback_grounded_answer
from kb.evidence_coverage import excerpt_cues
from kb.evidence_questions import question_parts
from kb.excerpt_boundaries import ELLIPSIS


def test_ellipsis_keeps_an_unambiguous_owner_but_not_an_old_dataset_or_stage():
    parts = question_parts("What batch size did Solar Encoder use for pre-training? "
                           "Which batch size was used in fine tuning? How was Grid-48 tested?"
                           "\nQUERY SCOPE: Vega used 50 examples.")
    assert len(parts) == 3
    first, second, third = parts
    assert first.names == second.context == ("solar", "encoder")
    assert first.conditions == {"pretraining"} and second.conditions == {"finetuning"}
    assert not third.context and third.names == ("grid-48",)
    assert all("vega" not in p.keywords for p in parts)
    parts = question_parts("Compare Atlas and Orion. What sampling rate is used?")
    assert not parts[1].context
    assert not question_parts("Where is the source? Keep the discussion brief.")
    assert not question_parts("How? " * 500)
    assert not question_parts("How is the detector calibrated?")


def test_local_terms_bind_a_condition_to_the_sentence_that_mentions_it():
    parts = question_parts("Lumen 的额定频率是多少？实际频率是多少？微调时哪些参数改变了？")
    assert [p.conditions for p in parts] == [{"rated"}, {"actual"}, {"finetuning"}]
    assert parts[1].context == ("lumen",)
    first, second, _ = excerpt_cues(parts, "The rated frequency is 20 MHz.")
    assert first.condition and not second.condition and first.score > second.score > 0
    first, second, _ = excerpt_cues(parts, "The actual frequency was 15 MHz.")
    assert second.condition and not first.condition and second.score > first.score
    first, *_ = excerpt_cues(parts, "The rated frequency is given below." + ELLIPSIS + "A separate result is 90 Hz.")
    assert not first.number
    assert not excerpt_cues(parts, "Figure 5. The actual frequency varied [13].")[1].number


def _hits(rows):
    return [
        {"id": i, "text": text + " Further details follow.", "meta": {
            "source_path": source + ".md", "chunk_id": str(i), "page_start": i, "page_end": i,
            "local_evidence_excerpt": text,
        }} for i, (source, text) in enumerate(rows, 1)
    ]


def test_complementary_phrases_displace_a_generic_paper_only_in_library():
    question = "What patterns were generated in the previous cycle? What limited the maximum switching rate?"
    hits = _hits([
        ("a", "The previous cycle determined the patterns."),
        ("a", "The device was running continuously."),
        ("a", "We examined several patterns from the previous cycle."),
        ("b", "We considered the patterns."),
        ("a", "The maximum switching rate was limited to 8 kHz by the readout."),
    ])
    before = deepcopy(hits)

    def render(scope):
        return _fallback_grounded_answer(question, hits, agent_notes={"research_run": {"query_scope": scope}})

    text = render("library")
    assert "[1]" in text and "[5]" in text and "8 kHz" in text
    assert "[4]" in render("basket") and hits == before
    for key, value in (("evidence_ready", False), ("local_evidence_excerpt", "A different rate was 99 kHz.")):
        hits[4]["meta"][key] = value
        assert "[5]" not in render("library") and "99 kHz" not in render("library")
        hits = deepcopy(before)


def test_quantified_evidence_requires_its_own_phase_units_and_value():
    parts = question_parts("What was the rated detector frequency? How many cooling cycles were used?")
    assert excerpt_cues(parts, "The rated detector frequency was 8 MHz.")[0].value
    for text in [
        "The actual detector frequency was 6 MHz.",
        "The rated detector frequency changed after 8 ms.",
        "The rated detector frequency was recorded." + ELLIPSIS + "The motor ran at 8 MHz.",
        "Figure 4: Rated detector frequency 8 MHz.",
    ]:
        assert not excerpt_cues(parts, text)[0].value


def test_whole_library_can_replace_repeated_background_but_keeps_a_distinct_measurement():
    q = "What is the pulse width at the source? How long was the exposure duration? What is the sampling rate?"
    hits = _hits([
        ("lab", "At the source the pulse width was 8 ns."),
        ("lab", "Exposure duration varied during calibration."),
        ("lab", "The exposure duration was 25 ms."),
        ("survey", "Sampling was described previously."),
        ("lab", "The sampling rate was 45 kHz."),
    ])
    answer = _fallback_grounded_answer(q, hits, agent_notes={"research_run": {"query_scope": "library"}})
    assert all(t in answer for t in ("8 ns", "25 ms", "45 kHz"))
    assert "[4]" in _fallback_grounded_answer(q, hits, agent_notes={"research_run": {"query_scope": "basket"}})
