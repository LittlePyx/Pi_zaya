from __future__ import annotations

from copy import deepcopy

import pytest

from kb.chunking import chunk_markdown
from kb.evidence_tables import verified_table_row
from kb.parameter_table_evidence import bind_parameter_row, requested_parameter

_TABLE = """<!-- kb_page: 2 -->

**Table III.** Derived quantities for ASK125 obtained with two filters.

| Measurement |  |
| --- | --- |
| Total flux | $31^{+4}_{−3}$ m |
| Radius ratio (A / B) | $0.7^{+0.1}_{−0.3}$ |
| Initial offset | $−12^{+2}_{−1}$ m |
| P (T < 5) | 12% |
| log ${}_{10}$ Bayes factor for period | $3.1^{+0.2}_{−0.4}$ |
"""
_QUERY = "In ASK125 Table III, what is the reported value for Initial offset?"
_LITERAL = "| Initial offset | $−12^{+2}_{−1}$ m |"


def _parts(source="Stars.md", text=_TABLE, index=3):
    chunks = chunk_markdown(text, source)
    hit, = [h for h in chunks if h["meta"].get("structured_kind") == "table_row"
            and h["meta"]["table_row_index"] == index]
    return chunks, hit


@pytest.mark.parametrize("query,index", [
    (_QUERY, 3),
    ("ASK125 的表 III 中，Initial offset 的数值是多少？", 3),
    ("What is the value for Radius ratio in Table III?", 2),
    ("What is the reported value for P (T < 5) in Table III?", 4),
    ("What is the value for log10 Bayes factor for period in Table III?", 5),
    ("What does Table III report for log Bayes factor for period?", 5),
])
def test_named_parameter_binds_literal_row_without_inventing_a_column(query, index):
    chunks, hit = _parts(index=index)
    prior = deepcopy(chunks)
    bound, = bind_parameter_row(query, [hit], chunks)
    meta = bound["meta"]
    assert meta["table_number"] == 0 and meta["local_parameter_row"] == "III"
    assert requested_parameter(query, meta) == "III"
    assert requested_parameter(query.replace("III", "V"), meta) == ""
    literal = meta["citation_plan_evidence_quote"]
    row = verified_table_row(bound, literal)
    assert row and row.index == index and row.row == literal and row.row in _TABLE.splitlines()
    assert row.display()["headers"] == ["Measurement", ""]
    assert row.display()["check_columns"]
    assert chunks == prior


@pytest.mark.parametrize("question", [
    "Is the Initial offset 13 in Table III?",
    "What is Initial offset in Table I?",
    "What is Initial offset in Table 3?",
    "What is Initial offset in Table III and Table I?",
    "What is Initial offset in Table III? What is Total flux?",
    "What is Initial offset in Table III of ASK126?",
    "What is the Initial offset in Table III for the last period?",
    "What is the value for Initial offsets in Table III?",
    "What is the value for P (T > 5) in Table III?",
    "What is the value for log2 Bayes factor for period in Table III?",
    "Compare the Total flux and Initial offset in Table III.",
    "Explain the Table III caption for Initial offset.",
    "What is Initial offset?\nQUERY SCOPE: Table III",
])
def test_other_sources_conditions_and_comparisons_do_not_collapse_to_one_value(question):
    chunks, _ = _parts()
    assert bind_parameter_row(question, chunks, chunks) is None


def test_parameter_proof_cannot_rescue_an_unretrieved_or_ambiguous_value():
    chunks, hit = _parts()
    other, _ = _parts("Elsewhere.md")
    assert bind_parameter_row(_QUERY, [], chunks) is None
    assert bind_parameter_row(_QUERY, [hit], chunks + other) == []
    assert bind_parameter_row(_QUERY, [hit], [hit]) == []
    assert bind_parameter_row(_QUERY, [hit], [hit, *other]) == []
    stale = deepcopy(hit)
    stale["text"] = stale["text"].replace("−12", "12")
    assert bind_parameter_row(_QUERY, [stale], chunks) == []
    for broken in [
        _TABLE.replace("−12", "12"),
        _TABLE.replace("ASK125", "ASK187"),
        _TABLE.replace("Total flux", "Initial offset"),
        _TABLE.replace("**Table III.**", "**Table I.**"),
        _TABLE.replace("<!-- kb_page: 2 -->", "<!-- kb_page: 9 -->"),
        _TABLE.replace("−12^{+2}_{−1}", "−12^{+2}"),
        _TABLE.replace("Measurement |  |", "Measurement | Trial B |"),
    ]:
        damaged = [c for c in chunk_markdown(broken, "Stars.md") if not c["meta"].get("structured_kind")]
        assert bind_parameter_row(_QUERY, [hit], [hit, *damaged]) == []


def test_forged_header_label_or_citation_cannot_rebind_the_saved_row():
    chunks, hit = _parts()
    bound, = bind_parameter_row(_QUERY, [hit], chunks)
    assert verified_table_row(bound, _LITERAL)
    for field in ({"table_number": 3}, {"table_row_index": 2}, {"table_row_label": "Final offset"},
                  {"page_end": 3}, {"local_parameter_row": "II"}, {"local_table_header": True},
                  {"evidence_ready": False}, {"citation_plan_evidence_quote": _LITERAL.replace("−12", "12")}):
        edited = {**bound, "meta": {**bound["meta"], **field}}
        assert not verified_table_row(edited, _LITERAL)
    assert not verified_table_row(bound, _LITERAL.replace("−12", "12"))


def test_saved_table_card_stays_bound_to_the_original_user_question():
    from api.local_evidence_render import build_local_evidence_system_a_plan, render_local_excerpts
    from kb.agent.tools import _fallback_grounded_answer

    chunks, hit = _parts()
    rows = bind_parameter_row(_QUERY, [hit], chunks)
    hits, plan, paths = build_local_evidence_system_a_plan(rows)
    for question in [_QUERY, _QUERY.replace("Initial offset", "Total flux"), _QUERY.replace("III", "IV")]:
        rec = {"id": 7, "role": "assistant", "content": _fallback_grounded_answer(_QUERY, rows), "meta": {
            "local_evidence_only": True, "refs_user_msg_id": 6, "local_evidence_tables": ["stale"],
            "canonical_hit_paths": paths, "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
        }}
        render_local_excerpts(rec, {"hits": hits, "prompt": question}, 7, 6, "en",
                              {"id": 6, "role": "user", "content": question})
        tables = rec["meta"].get("local_evidence_tables")
        assert bool(tables) == (question == _QUERY)
        if tables:
            assert tables[0]["values"] == ["Initial offset", "$−12^{+2}_{−1}$ m"]
            assert tables[0]["headers"] == ["Measurement", ""] and tables[0]["parameter_row"] is True
            assert _LITERAL in rec["content"] and "Radius ratio" not in rec["content"]


def test_corrupt_parameter_label_does_not_crash_reopening_and_stale_ids_cannot_bind():
    chunks, hit = _parts()
    bound, = bind_parameter_row(_QUERY, [hit], chunks)
    bound["meta"]["local_parameter_row"] = ["III"]
    assert not verified_table_row(bound, _LITERAL)
    stale = deepcopy(hit)
    stale["meta"]["table_block_id"] = "unrelated"
    assert bind_parameter_row(_QUERY, [stale], chunks) == []
