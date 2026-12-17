"""A library may contain many papers mentioning the same technique."""
from __future__ import annotations

from copy import deepcopy

import pytest

from kb.agent.companion_passages import companion_passages, visible_companions
from kb.agent.tools import _fallback_grounded_answer


def _hit(source, text, n, **attrs):
    return {"text": text, "meta": {"source_path": source + ".md", "chunk_id": str(n),
                                    "local_evidence_excerpt": text, "page_start": n, "page_end": n, **attrs}}


def _answer(query, hits, scope="library"):
    return _fallback_grounded_answer(query, hits, agent_notes={"research_run": {"query_scope": scope}})


def test_how_far_prefers_the_actual_distance_to_an_unrelated_length():
    query = "How far was the sample? How was the observation made? What was the frequency range?"
    hits = [_hit("site", "The observation was made with an array of cameras.", 1),
            _hit("site", "Three detectors recorded measurements at the same site.", 2),
            _hit("site", "The complete frequency range extended from 60 to 900 Hz.", 3),
            _hit("site", "The cable length was 90 m, with a frequency of 80 Hz.", 4),
            _hit("site", "We measured a distance of 36 km to the sample.", 5)]
    answer = _answer(query, hits)
    assert "36 km" in answer and "60 to 900 Hz" in answer and "[1]" in answer


_RULE = "The generator chooses 20% of the signals uniformly at random."
_CONDITION = "If a signal is chosen, it is processed 70% of the time and removed 30% of the time."
_LEAD = "In our experiment, Orion randomly sampled 20% of the input signals."
_QUERY = ("What fraction of input signals are randomly sampled by Orion? "
          "Which field recording corpus supplied the observations? How many epochs were used for training?")


def _sampling_case():
    hits = [
        _hit("other", "The latest setup was used during training.", 1),
        _hit("system", _LEAD, 4),
        _hit("system", "For training we used a total of 37 epochs and checked convergence.", 2),
        _hit("system", "We used the coastal field recording corpus for all observations.", 3),
        _hit("other", "The development budget also covered the equipment.", 8),
    ]
    hits[1]["text"] += " However, the probability rule applies only to this experiment. " + _RULE + " " + _CONDITION
    return hits


def test_conditional_probabilities_get_independent_locations_without_eliding_qualifiers():
    hits = _sampling_case()
    before = deepcopy(hits)
    assert companion_passages(_QUERY, hits) == hits
    after = companion_passages(_QUERY, hits, full_library=True)
    assert hits == before and len(after) == len(hits)
    assert after[1] == hits[1] and after[-1]["text"] == hits[1]["text"]
    meta = after[-1]["meta"]
    assert meta["source_path"] == "system.md" and meta["chunk_id"] == "4" and meta["page_start"] == 4
    assert meta["local_companion_of"] == 2 and meta["local_evidence_excerpt"] == _RULE + " " + _CONDITION
    assert "local_excerpt_gaps" not in meta
    selected = list(enumerate(after[:4], 1))
    assert visible_companions(_QUERY, after, selected) == selected
    visible = visible_companions(_QUERY, after, selected, full_library=True)
    assert {i for i, _ in visible} == {2, 3, 4, 5}
    answer = _answer(_QUERY, after)
    assert "[2]" in answer and "[5]" in answer and "70%" in answer and "30%" in answer


@pytest.mark.parametrize("protection", ["structured_kind", "local_phrase_match", "citation_plan_evidence_quote",
                                        "local_table_row", "local_companion_of", "named", "unready"])
def test_do_not_displace_a_protected_passage_for_a_probability_rule(protection):
    hits = _sampling_case()
    if protection == "named":
        hits[-1] = _hit("other", "The Orion project was excluded from this evaluation.", 8)
    elif protection == "unready":
        hits[-1]["meta"]["evidence_ready"] = False
    else:
        hits[-1]["meta"][protection] = "locked"
    assert companion_passages(_QUERY, hits, full_library=True) == hits


def test_second_result_can_be_an_incidental_mention_but_the_lead_is_unchanged():
    hits = _sampling_case()
    alternate = _hit("third", "There was also a training set.", 12)
    hits = [hits[0], alternate, *hits[1:4]]
    after = companion_passages(_QUERY, hits, full_library=True)
    assert after[0] == hits[0] and after[1]["meta"]["local_companion_of"] == 3
    assert after[1]["meta"]["chunk_id"] == hits[2]["meta"]["chunk_id"]
    hits[1] = _hit("third", "Orion used a different field recording corpus.", 12)
    assert companion_passages(_QUERY, hits, full_library=True) == hits


def test_corresponding_parameters_retain_values_with_each_experiment():
    prompt = ("What pulse duration and repetition frequency were measured in the first experiment? "
              "What corresponding parameters were measured in the second experiment?")
    hits = [
        _hit("south", "The second experiment changed the pulse duration during calibration.", 1),
        _hit("north", "In our first experiment we measured a pulse duration of 14 ns and repetition frequency of 24 MHz.", 2),
        _hit("north", "The first experiment measured the pulse duration repeatedly.", 3),
        _hit("south", "We also measured the repetition frequency in the second experiment.", 4),
        _hit("south", "In the second experiment we measured a pulse duration of 16 ns and repetition frequency of 28 MHz.", 5),
    ]
    answer = _answer(prompt, hits)
    assert "24 MHz" in answer and "28 MHz" in answer and "[2]" in answer and "[5]" in answer
    assert answer.count("\n- ") == 4
    claimed = _hit("south", "The rated pulse duration was 16 ns and repetition frequency was 28 MHz.", 5)
    assert "28 MHz" not in _answer(prompt, [*hits[:4], claimed])
    hits[4]["meta"]["local_evidence_excerpt"] = "No observation in this document."
    assert "28 MHz" not in _answer(prompt, hits)


@pytest.mark.parametrize("topic, last", [("datasets", 5), ("coastal datasets", 4), ("tidal observations", 4)])
def test_unscored_lead_allows_generic_replacements_but_preserves_specific_subjects(topic, last):
    from kb.evidence_coverage import Excerpt
    from kb.evidence_method_display import prefer_visible_statement

    prompt = f"Which baseline models were tested? Which {topic} were used in the comparison?"
    texts = ["The setup was developed in the northern laboratory.",
             "The first baseline is evaluated on small samples.",
             f"The survey {topic} were divided into groups.",
             f"The same {topic} were used for secondary analysis.",
             "We use the nearest neighbor classifier as the baseline."]
    hits = [_hit("study", text, n) for n, text in enumerate(texts, 1)]
    hits[0]["meta"].pop("local_evidence_excerpt")
    candidates = {i: Excerpt("study.md", t, set(), set(), 0.0, False, (), False, False, False, frozenset())
                  for i, t in enumerate(texts, 1) if i != 1}

    def slots():
        selected = list(enumerate(hits[:4], 1))
        prefer_visible_statement(prompt, hits, selected, candidates, lambda h: h["text"].rstrip("."))
        assert all(hit is hits[i - 1] for i, hit in selected)
        return [i for i, _ in selected]

    assert slots() == [1, 2, 3, last]
    hits[0]["meta"]["source_path"] = "other.md"
    assert slots() == [1, 2, 3, 4]
    hits[0]["meta"]["source_path"] = "study.md"
    hits[-1]["meta"]["excerpt_left_clipped"] = True
    assert slots() == [1, 2, 3, 4]


@pytest.mark.parametrize("follow_up, last", [
    ("The prior trials were developed for unrelated tasks.", 5),
    ("In prior trials the sensor achieved an accuracy of 92%.", 4),
])
def test_an_unqualified_follow_up_needs_more_than_the_same_repeated_phrase(follow_up, last):
    question = "How does accuracy compare to prior trials? What prior trials did the authors use?"
    rows = ["The submission references the associated calibration files.",
            "Instrument accuracy was 73% after recalibration.",
            "Prior trials included the fixed bias correction scheme.",
            follow_up,
            "We compare with prior trials from our own research program.",
            "The efficiency improvements are illustrated in the appendix."]
    hits = [_hit(source, text, i) for i, (source, text) in enumerate(zip("ABCCDE", rows), 1)]
    answer = _answer(question, hits)
    assert sum(line.startswith("- ") and line.endswith("].") for line in answer.splitlines()) == 4
    assert f"[{last}]." in answer and f"[{9-last}]." not in answer
    assert "[1]." in answer and "[2]." in answer and "[3]." in answer


_LIBRARY = ("How are control traces used for peak detection? What maximum sampling rate was measured? "
            "Which filter limits noise in Luma?")


def _cross_field(opening):
    texts = [
        opening,
        "The detector uses control traces for peak detection during controlled tests.",
        "The measured sampling rate of 600 Hz was adequate for routine use.",
        "Luma uses a twin filter that limits noise in each recorded signal.",
        "Our traces were part of a large archive.",
        "We measured a maximum sampling rate of 1200 Hz during the rapid scan.",
    ]
    rows = [_hit(src, t, i) for i, (src, t) in enumerate(zip("ABBBCB", texts), 1)]
    rows[0]["text"] += (" The archive describes several unrelated catalog entries in the taxonomic "
                        "register and its regional databases.")
    return rows


def test_one_unqualified_homonym_does_not_hide_the_only_description_of_an_instrument():
    hits = _cross_field("Each filter was stored in a separate record.")
    original = deepcopy(hits)
    answer = _answer(_LIBRARY, hits)
    assert hits == original and "[1]" not in answer and "[5]" not in answer
    for index in (2, 3, 4, 6):
        assert any(hits[index - 1]["text"].rstrip(".") in line and f"[{index}]" in line
                   for line in answer.splitlines())
    assert answer.count("\n- ") == 4
    for scope in ("current_paper", "basket"):
        assert "[1]" in _answer(_LIBRARY, hits, scope)


@pytest.mark.parametrize("opening", [
    "No filter was included in our survey.", "The filter removed 14 responses.",
    "We selected only the filter prescribed for this technique.",
    "A filter in the Luma dataset was removed.", "We recorded a control trace for each filter.",
])
def test_a_name_quantity_or_qualification_protects_the_original_leading_source(opening):
    assert "[1]" in _answer(_LIBRARY, _cross_field(opening))


@pytest.mark.parametrize("guard", ["comparison", "fixed", "clipped", "plan", "changed_source", "missing_subject"])
def test_a_missing_phrase_does_not_justify_a_change_for_a_comparison_or_an_unreliable_candidate(guard):
    hits = _cross_field("Each filter was stored in a separate record.")
    prompt = _LIBRARY
    if guard == "comparison":
        prompt = prompt.replace("Which filter", "Which other filter")
    elif guard == "fixed":
        hits[0]["meta"]["local_phrase_match"] = True
    elif guard == "clipped":
        hits[3]["meta"]["excerpt_right_clipped"] = True
    elif guard == "plan":
        hits[3] = _hit("B", "In future work, Luma will use a filter to limit noise in each signal.", 4)
    elif guard == "changed_source":
        hits[3]["meta"]["source_path"] = "other.md"
    else:
        hits[3] = _hit("B", "We use a twin filter to limit noise in each signal.", 4)
    assert "[1]" in _answer(prompt, hits)
