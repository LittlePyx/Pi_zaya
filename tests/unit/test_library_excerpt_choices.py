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
