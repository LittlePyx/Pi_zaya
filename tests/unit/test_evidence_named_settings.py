from __future__ import annotations

from copy import deepcopy

import pytest

from kb.evidence_library_topics import prefer_named_settings
from kb.evidence_questions import question_parts

_DISTINCT = "Which weight decay did Daylight use? What batch size was used for Blackbird?"
_SAME = "What weight decay did Daylight use? What was its batch size?"


def _hit(source: str, text: str) -> dict:
    return {"text": text, "meta": {"source_path": source}}


def _settings(shared=False):
    return dict(
        query=_SAME if shared else _DISTINCT,
        rows=[
            _hit("survey.md", "Notes about weight decay and batch size."),
            _hit("day.md", "We use weight decay of 0.03 and a batch size of 32."),
            _hit("bird.md", "We use a batch size of 256."),
            _hit("tail.md", "We use weight decay of 0.15 and a batch size of 16."),
        ],
        scores=[[7, 3], [9, 8], [0, 10], [15, 15]],
        hints=[{"day.md": 7, "survey.md": 5}, {"day.md" if shared else "bird.md": 6}],
        ranked=[0, 2, 1, 3], limit=3,
    )


def _rank(query, **settings):
    return prefer_named_settings(query, question_parts(query), **settings)


@pytest.mark.parametrize("shared", [True, False])
def test_named_settings_reorder_only_the_shortlist_and_preserve_raw_hits(shared):
    args = _settings(shared)
    before = deepcopy(args)
    assert _rank(**args) == [1, 0, 2, 3]
    assert args == before
    args["ranked"] = [0, 2, 3, 1]
    assert _rank(**args) == args["ranked"]


def test_each_report_needs_its_own_explicit_value_and_available_prose():
    for value in ("We measured speed at 36 Hz.", "We will use a batch size of 256.", "Batch size [256]."):
        args = _settings()
        args["rows"][2]["text"] = value
        assert _rank(**args) == args["ranked"]
    args = _settings(True)
    args["rows"][1]["text"] = "We applied a weight decay of 0.03."
    assert _rank(**args) == args["ranked"]
    args = _settings()
    args["rows"][1]["meta"]["evidence_ready"] = False
    assert _rank(**args) == args["ranked"]
    args = _settings()
    args["query"] = _DISTINCT.replace("weight decay", "momentum and weight decay")
    assert _rank(**args) == args["ranked"]


@pytest.mark.parametrize("owner", [
    {"day.md": 5}, {"day.md": 7, "survey.md": 7}, {"missing.md": 8}, {"survey.md": 7}, {"bird.md": 9}, {},
])
def test_ambiguous_weak_and_missing_sources_keep_the_lead(owner):
    args = _settings()
    args["hints"][0] = owner
    assert _rank(**args) == args["ranked"]


def test_an_inherited_subject_must_have_consistent_support_and_win_on_the_pair():
    args = _settings()
    args["query"] = _SAME
    assert _rank(**args) == args["ranked"]
    args = _settings(True)
    args["scores"][0] = [7, 10]
    assert _rank(**args) == args["ranked"]
    args = _settings()
    args["scores"][1][0] = 7
    assert _rank(**args) == args["ranked"]


@pytest.mark.parametrize("query", [
    _DISTINCT.replace("use?", "use according to the references?"),
    _DISTINCT.replace("use?", "use in Table 4?"),
    _DISTINCT.replace("Blackbird", "Blackbird AX123"),
    "Which weight decay did Daylight use? What did Moonbeam change?",
    "Which weight decay did Daylight use?",
])
def test_other_intents_have_their_own_ranking_rules(query):
    args = _settings()
    args["query"] = query
    assert _rank(**args) == args["ranked"]
