from __future__ import annotations

from copy import deepcopy

import pytest

from kb.agent.tools import _fallback_grounded_answer
from kb.evidence_incidental_matches import prefer_report, prefer_visible_report
from kb.evidence_questions import question_parts
from kb.retriever import BM25Retriever


_QUERY = "Where was Quartz Ridge surveyed? Which altimeter did they use?"
_REPORT = "We used a laser altimeter for the original survey."


def _hit(name, n, text):
    return {"id": f"{name}/{n}", "text": text, "meta": {
        "source_path": name + ".md", "source_name": name, "chunk_id": str(n),
        "page_start": n, "page_end": n, "local_evidence_excerpt": text,
    }}


def _rows():
    return [
        _hit("map", 1, "Quartz Ridge was surveyed along the western coast of the island."),
        _hit("map", 2, "The Quartz Ridge survey lasted for seven months."),
        _hit("map", 3, "Our survey used three calibrated sensors on the shoreline."),
        _hit("cells", 1, "survey & surveyed & surveying & 379"),
        _hit("thanks", 1, "ACKNOWLEDGMENTS\nNational Science Grant 42 and its contributors."),
        _hit("other", 1, "Our algorithm improves recognition in microscopic imaging."),
        _hit("map", 4, _REPORT),
    ]


def _swap(rows, query=_QUERY):
    return prefer_report(query, question_parts(query), rows,
                         [[10, 0], [8, 0], [4, 0], [2, 0], [0, 0], [1, 0], [0, 4]],
                         list(range(len(rows))), 6)


def test_restore_literal_method_from_same_source_without_mutating_rows():
    rows = _rows()
    before = deepcopy(rows)
    assert _swap(rows) == (3, 6, _REPORT)
    assert rows == before
    prepared = rows[:3] + [rows[6], rows[4], rows[5]]
    displayed = _fallback_grounded_answer(_QUERY, prepared, agent_notes={"research_run": {"query_scope": "library"}})
    assert _REPORT[:-1] + " [4]." in displayed
    assert "ACKNOWLEDGMENTS" not in displayed and displayed.count("\n- ") == 4


@pytest.mark.parametrize("case", [
    "explicit_table", "explicit_funding", "other_subject", "different_source", "comparison", "no_subject",
    "unavailable", "hypothetical", "missing_term", "detached", "not_complete", "structured", "unique_term",
])
def test_keep_table_or_existing_scope_when_not_an_unambiguous_method_follow_up(case):
    rows = _rows()
    query = _QUERY
    if case == "explicit_table":
        query += " Show Table 5."
    elif case == "explicit_funding":
        query += " Who funded it?"
    elif case == "other_subject":
        query = query.replace("did they use", "did Forest Lake use")
    elif case == "comparison":
        query = query.replace("Which", "Compare which")
    elif case == "different_source":
        rows[6]["meta"]["source_path"] = "other.md"
    elif case == "no_subject":
        rows[0]["text"] = rows[1]["text"] = "A survey of Quartz at Ridge Camp."
    elif case == "unavailable":
        rows[6]["meta"]["evidence_ready"] = False
    elif case == "hypothetical":
        rows[6]["text"] = "In future work we will use another laser altimeter."
    elif case == "missing_term":
        rows[6]["text"] = "We used a laser instrument in this survey."
    elif case == "detached":
        rows[6]["text"] = "The altimeter was tested. We used another instrument for the actual survey."
    elif case == "not_complete":
        rows[6]["text"] = _REPORT[:-1]
    elif case == "structured":
        rows[3]["meta"]["structured_kind"] = "table"
        rows[4]["meta"]["structured_kind"] = "table"
    elif case == "unique_term":
        rows[3]["text"] = rows[4]["text"] = "altimeter & code & 56 & 92"
    assert _swap(rows, query) is None


@pytest.mark.parametrize("other", [
    "The alternate reading was 739 metres.", "No such method was valid.", "These are the altimeter findings.",
    "The researchers only visited in summer.", "另一份测量结果不适用。", "This result was obtained elsewhere.",
])
def test_do_not_remove_another_papers_constraints_or_use_an_invisible_sentence(other):
    rows = _rows()
    hits = rows[:3] + [_hit("other", 1, other), rows[6]]
    selected = [(i+1, h) for i, h in enumerate(hits[:4])]
    original = deepcopy(selected)
    prefer_visible_report(_QUERY, hits, selected, lambda h: h["text"].split("laser")[0])
    assert selected == original
    prefer_visible_report(_QUERY, hits, selected, lambda h: h["text"])
    if other.startswith("This result"):
        assert selected[-1] == (5, hits[-1])
    else:
        assert selected == original


def test_weak_opening_hints_do_not_exhaust_follow_ups_for_a_repeated_subject(monkeypatch):
    hits = _rows()[:3]
    hits += [_hit("paper" + str(n), 1, "Distant measurements with a laser altimeter.") for n in range(3)]
    many = [_hit("paper" + str(n), p, "A related altimeter and local survey.") for n in range(3) for p in range(2, 12)]
    rows = hits + many + [_hit("map", 4, _REPORT)]
    before = deepcopy(rows)
    index = BM25Retriever(rows)
    parts = question_parts(_QUERY)
    hints = [{r["meta"]["source_path"]: (2 if "paper" in r["id"] else 0) for r in rows} for _ in parts]
    monkeypatch.setattr("kb.evidence_source_focus._source_scores", lambda *_: hints)
    extra, _ = index.paper_candidates(parts, hits, list(range(len(hits))), 6)
    assert len(extra) <= 18 and any(row["id"] == "map/4" for row in extra)
    assert rows == before


@pytest.mark.parametrize("extra, switched", [
    ("The altimeter was calibrated automatically [28].", True),
    ("The altimeter failed on the other test.", False),
    ("A second altimeter was reliable up to 470 m.", False),
    ("We used another altimeter for this survey.", False),
    ("The altimeter is the only tool compatible with our tests.", False),
])
def test_unrelated_shared_method_term_requires_the_actual_term_in_its_replacement(extra, switched):
    rows = _rows()
    rows[1]["text"] = rows[1]["meta"]["local_evidence_excerpt"] = (
        "The Quartz Ridge field crew adjusted the altimeter before the survey."
    )
    hits = rows[:3] + [_hit("other", 1, extra), rows[6]]
    selected = [(i+1, h) for i, h in enumerate(hits[:4])]
    prefer_visible_report(_QUERY, hits, selected, lambda h: h["text"].rstrip("."))
    assert selected[-1][0] == (5 if switched else 4)


def test_single_repeated_term_has_lower_priority_only_with_clear_subject_and_redundant_mention():
    rows = _rows()
    rows[3] = _hit("other", 1, "The valley was surveyed during the summer.")
    rows[4] = _hit("another", 1, "The network showed signs of saturation.")
    assert _swap(rows) == (3, 6, _REPORT)
    rows[1] = _hit("map", 2, "The survey lasted for seven months.")
    assert _swap(rows) is None
