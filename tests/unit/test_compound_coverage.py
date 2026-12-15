"""Small, independent examples for compound question handling and preview selection."""
from __future__ import annotations

from copy import deepcopy

from kb.agent.tools import _fallback_grounded_answer
from kb.evidence_coverage import bibliography_fragment, excerpt_cues
from kb.evidence_questions import _facets, question_parts, settings
from kb.excerpt_boundaries import ELLIPSIS
from kb.render_computation_cache import with_render_computation_cache


def test_bilingual_settings_keep_boundaries_and_overlapping_phase_names():
    assert settings("PRE-TRAINING, pre trained and pretrained") == {"pretraining"}
    assert settings("pre-testing, contest and trainable") == {"test"}
    assert settings("fine-tuned during training and validation") == {"finetuning", "optimized", "training", "validation"}
    assert settings("预训练微调后在测试集、验证集上实测") == {"pretraining", "finetuning", "actual", "test", "validation"}
    assert settings("实测试集") == {"actual", "test"}
    assert settings("初始训练和推理阶段，额定和实测值，调优后") == {
        "initial", "training", "inference", "rated", "actual", "optimized",
    }
    assert settings("pretrainers overestimate peaks in testable cases.") == set()


def test_a_single_search_reuses_only_immutable_analysis_and_never_spreads_expansions():
    prompt = "How was Atlas trained? What was the final batch size?"

    @with_render_computation_cache
    def search():
        parts = question_parts(prompt)
        first = parts.pop(0)
        _facets(prompt)[0][0].append("expansion")
        other = question_parts(prompt + "\nQUERY SCOPE: Unrelated")
        assert len(other) == 2 and other[0] is first
        assert "expansion" not in _facets(prompt)[0][0]
        assert question_parts(prompt.replace("Atlas", "Radar"))[0].names == ("radar",)
        return first

    assert search() is not search()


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


def test_journal_page_ranges_are_not_measurements_or_a_reason_to_switch_sources():
    from kb.multi_evidence_retrieval import complementary_excerpts

    refs = ("Thermal shielding in ice. Cold J 2008,5:12-31. Ice crystals at depth. "
            "Winter Res 2018;12:89–99.")
    assert bibliography_fragment(refs)
    assert not bibliography_fragment("The sample was held at 20:30-22:00 in 2012 and at 20:30-23:00 in 2015.")
    rows = [("a", "We examined ice crystals below the glacier."), ("a", refs),
            ("a", "Thermal shielding increased at depth.")]
    q = "How was thermal shielding assessed? Where were ice crystals found?"

    def selected(query, sources):
        hits = _hits(sources)
        for h in hits:
            h["text"] = h["meta"]["local_evidence_excerpt"]
        pairs = complementary_excerpts(query, hits, list(enumerate(hits[:2], 1)))
        return [i for i, _ in pairs]

    assert selected(q, rows) == [1, 3]
    assert selected("Which references discuss thermal shielding? Where were ice crystals found?", rows) == [1, 2]
    assert selected(q, [*rows[:2], ("other", rows[2][1])]) == [1, 2]


def test_paper_name_does_not_count_as_a_matching_technical_phrase():
    parts = question_parts("How did Lunar Survey measure surface temperature? Was a calibration target used?")
    assert parts[0].names == ("lunar", "survey")
    assert not excerpt_cues(parts, "Lunar Survey describes a surface property.")[0].technical_phrase
    assert excerpt_cues(parts, "The surface temperature was estimated with an infrared sensor.")[0].technical_phrase


def test_single_study_requires_new_visible_method_details_before_replacing_a_balanced_slot():
    from kb.multi_evidence_retrieval import complementary_excerpts

    question = "What dataset is used? What evaluation metrics were reported?"

    def select(method, extra):
        rows = ["We used the glacier dataset for testing.", method,
                "We used glacier transects for training.", "The split sampled 140 glaciers.", extra]
        hits = _hits([("a", row) for row in rows])
        return [i for i, _ in complementary_excerpts(question, hits, list(enumerate(hits[:4], 1)))]

    answer = "We report precision and recall as evaluation metrics."
    missing = "The samples were normalized."
    background = "Prior work reported several evaluation metrics on this dataset."
    assert select(answer, background) == [1, 2, 3, 4]
    assert select(missing, background + ELLIPSIS + "An unrelated note mentions precision.") == [1, 2, 3, 4]
    assert select(missing, answer) == [1, 2, 3, 5]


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


def test_preparation_and_display_reuse_question_analysis_only_within_each_call(monkeypatch, tmp_path):
    from kb import evidence_questions
    from kb.agent.runner import _prepare_scoped_evidence

    query = "What was the output power? What was the sampling rate?"
    rows = _hits([
        ("a", "We used a sampling rate of 25 GHz."),
        ("a", "The output power was 65 W."),
        ("b", "Detector calibration preceded every measurement."),
        ("b", "The sampling rate was held constant."),
        ("a", "We performed three trials."),
        ("a", "Temperature did not change."),
    ])
    split = evidence_questions._parts
    seen = []

    def count(prompt):
        seen.append(prompt)
        return split(prompt)

    monkeypatch.setattr(evidence_questions, "_parts", count)
    for _ in range(2):
        seen.clear()
        hits, _confidence = _prepare_scoped_evidence(query, deepcopy(rows), {}, {"query_scope": "library"}, tmp_path, None)
        assert seen == [query]
        seen.clear()
        answer = _fallback_grounded_answer(query, hits, agent_notes={"research_run": {"query_scope": "library"}})
        assert "25 GHz" in answer and "65 W" in answer
        assert seen == [query]


def test_reference_ranges_need_two_printed_entries_even_when_years_repeat():
    for year in ("1957", "2026"):
        first = f"A. Lee. Solar studies. 14: 151-160 ({year})."
        second = f"T. Lin. Sun studies. 18(1), 89–100 ({year})."
        assert bibliography_fragment(first + " " + second)
        assert not bibliography_fragment(first + f" Reported by Lee in {year}.")
        assert not bibliography_fragment("The sensors, 19-20 and 20-21, were used in 2026.")
    assert bibliography_fragment("A. Lee, 1991, 20: 51-62. B. Lee, 2002, 22: 15–22.")


def test_citation_lists_keep_decimal_values_and_unclosed_numeric_labels():
    from kb.evidence_priorities import passage_features

    line = "Sensors [12, 14–16,19-21] used 0.15 mW and [٢, ٣] used 5.2 mW."
    plain = passage_features(line)[0][0]
    assert "[" not in plain and "0.15 mW" in plain and "5.2 mW" in plain
    unfinished = "Measured levels [12345678 at the first detector."
    assert passage_features(unfinished)[0][0] == unfinished
