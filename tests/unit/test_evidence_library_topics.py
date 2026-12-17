from __future__ import annotations

from copy import deepcopy

import pytest

from kb.agent import tools
from kb.evidence_library_topics import prefer_subject_matches
from kb.evidence_priorities import _GENERIC
from kb.evidence_questions import question_parts
from kb.multi_evidence_retrieval import search_hits_with_fallback
from kb.retriever import BM25Retriever

_QUERY = "How did they collect polar samples? What water temperature did they measure?"


def _row(name: str, text: str, n: int = 1, **meta) -> dict:
    return {"text": text, "id": f"{name}/{n}",
            "meta": {"source_path": name + ".md", "chunk_id": str(n), **meta}}


def _pool():
    return [
        _row("generic", "How did they do it? What did they say? What did they do? How did they?"),
        _row("ice", "To collect polar samples we drilled through the ice.", title="Polar samples from the ice shelf"),
        _row("data", "The water temperature at depth was 3.1 degrees."),
        _row("field", "The records include polar samples and field measurements."),
        _row("ship", "They measured the water temperature in the open sea."),
        _row("noise", "How did they know about our findings?"),
    ]


def test_promote_a_real_answer_with_no_change_to_the_queries_cost_or_hit_identities(monkeypatch):
    rows = _pool() + [_row(f"n{i}", "Other content about the physical properties of solids.") for i in range(24)]
    before = deepcopy(rows)
    db = BM25Retriever(rows)
    search = db.search
    calls = []

    def record(query, top_k):
        calls.append((query, top_k))
        return search(query, top_k=top_k)

    monkeypatch.setattr(db, "search", record)
    base, scores, *other = search_hits_with_fallback(_QUERY, db, 4, None, allow_translate=False)
    original = calls.copy()
    calls.clear()
    hits, weights, *rest = search_hits_with_fallback(_QUERY, db, 4, None, allow_translate=False, full_library=True)
    assert calls == original and other == rest
    assert base[0]["id"] == "generic/1" and hits[0]["id"] == "ice/1"
    assert {h["id"] for h in hits[:4]} == {"ice/1", "ship/1", "field/1", "data/1"}
    assert sorted((h["id"], s) for h, s in zip(hits, weights)) == sorted((h["id"], s) for h, s in zip(base, scores))
    assert rows == before


def test_only_an_unrestricted_library_question_enables_topic_priority(tmp_path, monkeypatch):
    rows = _pool()
    monkeypatch.setattr(tools, "load_all_chunks", lambda _: rows)
    observed = []
    search = tools.search_hits_with_fallback

    def record(*a, **kw):
        observed.append(kw.get("full_library", False))
        return search(*a, **kw)

    monkeypatch.setattr(tools, "search_hits_with_fallback", record)
    tools.retrieve_evidence(_QUERY, db_dir=tmp_path)
    assert observed == [True]
    for paths, query in ((["ice.md"], _QUERY), (["ice.md", "data.md"], _QUERY),
                         ([r["meta"]["source_path"] for r in rows], _QUERY),
                         (None, 'In the paper "Polar samples from the ice shelf", ' + _QUERY)):
        observed.clear()
        tools.retrieve_evidence(query, db_dir=tmp_path, source_paths=paths)
        assert observed and not any(observed)


@pytest.mark.parametrize("extra, hints, question", [
    ({"title": "Water Measurements"}, {}, _QUERY),
    ({"structured_kind": "table_row"}, {}, _QUERY),
    ({}, {"generic.md": 3}, _QUERY),
    ({}, {}, "In RD4800 " + _QUERY),
    ({}, {}, "北极采样时，" + _QUERY),
])
def test_titles_hints_non_english_questions_and_structured_evidence_keep_their_place(extra, hints, question):
    rows = _pool()[:3]
    rows[0]["meta"].update(extra)
    order = [0, 1, 2]
    assert prefer_subject_matches(question, question_parts(question), rows, [[0, 0], [6, 0], [0, 9]],
                                  order, 3, [hints, {}], _GENERIC) == order


def test_a_summary_does_not_displace_an_answer_or_supply_a_second_slot_for_the_same_detail():
    rows = _pool()[:3] + [
        _row("ice", "Polar samples and water temperature are the two topics in this study.", 2),
        _row("north", "We collect polar samples in January in the northern region."),
    ]
    order = list(range(len(rows)))
    scores = [[0, 0], [8, 0], [0, 9], [5, 4], [6, 0]]
    ranked = prefer_subject_matches(_QUERY, question_parts(_QUERY), rows, scores, order, 3, [{}, {}], _GENERIC)
    assert ranked[:3] == [1, 2, 4]
    assert sorted(ranked) == order == list(range(len(rows)))


@pytest.mark.parametrize("strength, expected", [(3.5, [1, 3, 0]), (9.0, [0, 1, 2])])
def test_long_identical_blocks_in_different_works_need_local_support(strength, expected):
    boilerplate = "Please state what methods and equipment the team used to collect samples. " * 3
    rows = [_row("manual-a", boilerplate), _pool()[1], _row("manual-b", boilerplate), _pool()[2]]
    scores = [[strength, 0], [8, 0], [strength, 0], [0, 7]]
    ranked = prefer_subject_matches(_QUERY, question_parts(_QUERY), rows, scores, [0, 1, 2, 3], 3, [{}, {}], _GENERIC)
    assert ranked[:3] == expected


def test_only_one_weak_match_is_not_a_reason_to_lose_a_named_subject():
    query = "How did the Tundra station collect polar samples? What water temperature did they measure?"
    rows = [_row("polar", "Measurements by Tundra."), *_pool()[1:3]]
    scores = [[0, 0], [8, 0], [0, 7]]
    ranked = prefer_subject_matches(query, question_parts(query), rows, scores, [0, 1, 2], 3, [{}, {}], _GENERIC)
    assert ranked == [0, 1, 2]


def test_a_phase_follow_up_needs_the_reported_choice_in_the_dominant_study():
    query = ("How did they calibrate the sensor? What filters were used for inference? "
             "Which threshold did the sensor reach?")
    figure = "Performance statistics and filter sizes during inference are shown in the graph."
    rows = [
        _row("sensor", "The sensor has a calibration step."),
        _row("sensor", "The sensor reached the required threshold.", 2),
        _row("other", figure),
        _row("survey", "Filters can be used in many systems."),
        _row("sensor", "The sensor requires stable measurements during inference. "
             "For this we use median filters to calibrate the sensor.", 3),
    ]
    scores = [[10, 0, 0], [0, 0, 9], [0, 6, 0], [0, 1.4, 0], [8, 3.4, 0]]
    order = list(range(5))

    def run(index=None, row=None, *, prompt=query):
        trial = deepcopy(rows)
        if row:
            trial[index] = row
        return prefer_subject_matches(prompt, question_parts(prompt), trial, scores, order, 4,
                                      [{}, {}, {}], _GENERIC)

    assert run() == [0, 1, 4, 3, 2]
    for text in [
        "We use filters for calibration. Later we report inference speed.",
        "The sensor runs inference.\n\nFor this we use median filters.",
        "The sensor runs inference. Another project used median filters for training.",
        "The sensor runs inference. For this we use median windows.",
        "The sensor runs inference. For this we use median filters during training.",
        "We use median filters for calibration but not for inference.",
        "The sensor runs inference.\n<!-- kb_page: 2 -->\nFor this we use median filters.",
    ]:
        assert run(4, _row("sensor", text, 3)) == order
    assert run(2, _row("other", "We use smoothing filters during inference.")) == order
    assert run(2, _row("other", "Median filters were used for inference.")) == order
    assert run(2, _row("other", figure, structured_kind="table")) == order
    assert run(prompt=query.replace("How did", "Compare methods, how did")) == order
    assert run(1, _row("third", "A different sensor reached its threshold.")) == order
    assert order == list(range(5))


def _question_list_ranking(lead, other="We recorded polar samples in ice and water temperature at depth.",
                           extra="We measured water temperature at 3.1 C while collecting polar samples.",
                           query=_QUERY, source="field", peak=7):
    rows = [_row("questions", lead), _row("field", other), _row("ship", "Daily records in the ship log."),
            _row(source, extra, 3)]
    return prefer_subject_matches(query, question_parts(query), rows, [[4, 0], [8, 5], [0, 3], [peak, peak]],
                                  [0, 1, 2, 3], 3, [{}, {}], _GENERIC)


_OPEN = "We ask two questions. Where can we collect polar samples? How cold is the water?"


def test_research_questions_alone_are_weaker_than_corroborating_measurements():
    assert _question_list_ranking(_OPEN) == [3, 1, 2, 0]
    for kwargs in [
        {"source": "other"}, {"peak": 6}, {"other": "We recorded water temperature at depth."},
        {"extra": "We will use polar samples to measure water temperature."},
        {"extra": "Where did we collect polar samples? How did we measure water temperature?"},
        {"query": "What questions did they ask about polar samples? What water temperature did they measure?"},
    ]:
        assert _question_list_ranking(_OPEN, **kwargs) == [0, 1, 2, 3]


@pytest.mark.parametrize("lead", [
    _OPEN + " We collected polar samples on land.",
    "We measured the water temperature at three depths. " + _OPEN,
    "We ask two questions. Where did we collect polar samples?",
])
def test_a_mixed_passage_or_a_single_question_keeps_its_rank(lead):
    assert _question_list_ranking(lead) == [0, 1, 2, 3]


def test_short_form_requires_the_full_term_in_the_opening_title():
    from kb.evidence_source_focus import _opening

    description = "SkyPath, short for Sky Path Tracker, predicts rain."
    introduced = _opening("x", [_row("x", "# SkyPath: A Rain Study\n" + description)])
    assert "skypath" in introduced.introduced
    other = _opening("x", [_row("x", "# A comparison\n" + description)])
    assert "skypath" not in other.introduced
    incidental = _opening("x", [_row("x", "# SkyPath: A Rain Study\nThe run was short for this study.")])
    assert "skypath" not in incidental.introduced


@pytest.mark.parametrize("guard", [
    "", "title", "ambiguous", "independent", "compare", "identifier", "unsupported", "different",
    "reported", "mention", "pinned", "lower", "future", "weak", "other_topic",
])
def test_only_demonstrated_single_subject_can_move_its_other_passage_ahead_of_coincidences(guard):
    from kb.evidence_library_topics import prefer_introduced_subject

    prompt = "What years did SkyPath train on? Which years were used for testing?"
    rows = [
        _row("x", "We train from 1988 to 1996 and test on 1997."),
        _row("y", "Three models were fitted on the same data."),
        _row("y", "The model trained from 2001 to 2008 and tested only on 2009.", 2),
        _row("y", "The test period began in January 2009.", 3),
    ]
    scores = [[8, 5], [3, 1], [14, 14], [7, 10]]
    hints = [{"x.md": 0, "y.md": 10}, {"x.md": 0, "y.md": 8}]
    order = list(range(len(rows)))
    if guard == "title":
        hints[0]["y.md"] = 3
    elif guard == "ambiguous":
        hints[0]["x.md"] = 10
    elif guard == "independent":
        prompt = prompt.replace("Which years", "Which TreeScan years")
    elif guard == "compare":
        prompt = prompt.replace("Which years", "In contrast, which years")
    elif guard == "identifier":
        prompt = prompt.replace("SkyPath", "PX741")
    elif guard == "unsupported":
        scores[2][1] = 6
    elif guard == "different":
        scores[0][1] = 15
    elif guard == "reported":
        hints[0]["x.md"] = 1
    elif guard == "mention":
        rows[0]["text"] += " This evaluation included SkyPath."
    elif guard == "pinned":
        rows[1]["meta"]["evidence_ready"] = False
    elif guard == "lower":
        scores[3] = [7, 7]
    elif guard == "future":
        rows[3]["text"] = "We plan to test on the following year."
    elif guard == "weak":
        hints[1]["y.md"] = 3
    elif guard == "other_topic":
        hints[1]["x.md"] = 8
    parts = question_parts(prompt)
    assert len(parts) == 2
    original = deepcopy((rows, scores, order, hints))
    result = prefer_introduced_subject(prompt, parts, rows, scores, order, 3, hints)
    assert result == (order if guard else [2, 1, 3, 0])
    assert original == (rows, scores, order, hints)
