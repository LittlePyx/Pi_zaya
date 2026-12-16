from __future__ import annotations

from copy import deepcopy
import re

import pytest

from kb.agent.tools import _fallback_grounded_answer
from kb.evidence_visible_lead import joint_lead

_QUERY = "Which sensor reports the acquisition frequency? What is the calibration uncertainty?"
_TEXT = [
    "A network model of mixed frequency bands was used.",
    "Other sensors can run slowly.",
    "The infrared sensor reports an acquisition frequency of 57 Hz.",
    "We measured a calibration uncertainty of only 0.01%.",
]


def _hits():
    return [{"text": text, "meta": {
        "source_path": s + ".md", "source_name": s, "chunk_id": f"{s}/{i}", "local_evidence_excerpt": text,
    }} for i, (s, text) in enumerate(zip("abcc", _TEXT))]


def test_full_library_reorders_only_the_final_display_and_preserves_original_indices():
    hits = _hits()
    before = deepcopy(hits)

    def bullets(scope):
        notes = {"research_run": {"query_scope": scope}}
        answer = _fallback_grounded_answer(_QUERY, hits, agent_notes=notes)
        return [s for s in answer.splitlines() if s.startswith("- ")]

    original = bullets("basket")
    shown = bullets("library")
    assert original == bullets("current_paper")
    assert shown == [original[i] for i in (2, 0, 1, 3)]
    assert re.findall(r" \[(\d+)\]\.", "\n".join(shown)) == ["3", "1", "2", "4"]
    assert hits == before


def test_display_order_and_hit_order_are_distinct_even_with_hidden_candidates():
    hits = _hits()
    hits.append({"text": "The acquisition frequency and calibration uncertainty are wrong.",
                 "meta": {"source_path": "a.md"}})
    previews = dict(zip((2, 1, 4, 3), [_TEXT[i] for i in (1, 0, 3, 2)]))
    assert joint_lead(_QUERY, hits, previews) == 3
    assert list(previews) == [2, 1, 4, 3]


def test_chinese_subquestions_can_be_supported_by_two_passages():
    prompt = "采集频率是多少？校准误差怎么测量？"
    text = ["另一项研究提到频率分布。", "有的软件不支持这种方法。", "传感器的采集频率为 30 Hz。", "校准误差使用已知样本重复测量了五次。"]
    assert joint_lead(prompt, _hits(), dict(enumerate(text, 1))) == 3


@pytest.mark.parametrize("key", [
    "evidence_ready", "local_phrase_match", "local_table_row", "structured_kind", "citation_plan_evidence_quote",
    "local_companion_of", "local_page_context_of", "local_symbol_sentence", "local_figure_tag",
    "local_numbered_estimate", "local_equation_image", "source_path",
])
def test_pinned_or_unavailable_excerpts_keep_their_order(key):
    hits = _hits()
    hits[1]["meta"][key] = {"evidence_ready": False, "source_path": ""}.get(key, True)
    assert not joint_lead(_QUERY, hits, dict(enumerate(_TEXT, 1)))


@pytest.mark.parametrize("case", [
    "same_topic", "duplicate", "only_one", "different_sources", "hidden", "fewer", "single",
    "strong_first", "identifier", "empty", "bad_rank", "equivalent",
])
def test_no_support_from_repeats_different_papers_or_unshown_context(case):
    hits = _hits()
    previews = dict(enumerate(_TEXT, 1))
    query = _QUERY
    if case == "same_topic":
        previews[4] = "Another sensor reports an acquisition frequency of 23 Hz."
    elif case == "duplicate":
        previews[4] = previews[3]
    elif case == "only_one":
        previews[3] += " " + previews[4]
        previews[4] = "Another question was studied."
    elif case == "different_sources":
        hits[3]["meta"]["source_path"] = "d.md"
    elif case == "hidden":
        previews[3] = "The infrared sensor was used."
    elif case == "fewer":
        previews.pop(2)
    elif case == "single":
        query = _QUERY.split("?")[0] + "?"
    elif case == "strong_first":
        previews[1] = " ".join(_TEXT[2:])
    elif case == "identifier":
        query = query.replace("Which sensor", "Which XTR18 sensor")
        previews[1] = "The XTR18 laser was used in that experiment."
    elif case == "empty":
        previews[3] = ""
    elif case == "bad_rank":
        previews[7] = previews.pop(4)
    elif case == "equivalent":
        hits[1]["meta"]["source_path"] = "a.md"
        previews.update({1: previews[3], 2: previews[4]})
    assert not joint_lead(query, hits, previews)


def test_two_sides_of_an_elision_are_scored_independently(monkeypatch):
    from kb import evidence_visible_lead as module

    captured = []

    def score(parts, fragments, weights):
        captured.extend(row["text"].strip() for row in fragments)
        return [[0] * len(parts) for _ in fragments]

    monkeypatch.setattr(module, "regional_scores", score)
    previews = dict(enumerate(_TEXT, 1))
    previews[3] = "The sensor reports acquisition frequency. […] An unrelated value was 57 Hz."
    assert not joint_lead(_QUERY, _hits(), previews)
    assert captured[2:4] == ["The sensor reports acquisition frequency.", "An unrelated value was 57 Hz."]
