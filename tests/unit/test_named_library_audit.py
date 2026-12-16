"""Cover uniquely titled sources and the scope of the title-based offline control."""
from __future__ import annotations

import hashlib

import pytest

from tools.research_qa import audit_named_library as audit

_ONE = "The signal increased by ten percent after the morning run."
_TWO = "The surface was measured by an independent team in Berlin."


def _record(title):
    return dict(title=title, full_text=[{"paragraphs": [_ONE, _TWO]}], qas=[
        dict(question_id=i, question=q, answers=[{"answer": {
            "unanswerable": False, "evidence": [p], "highlighted_evidence": [p],
        }}]) for i, (q, p) in enumerate([("By how much", _ONE), ("Who measured it?", _TWO)])
    ])


def test_title_must_be_unique_and_nonempty_with_unchanged_body():
    records = {"2112.0001": _record("First"), "2112.0002": _record("  A  Title "),
               "2112.0003": _record("a title"), "2112.0004": _record(" "),
               "2112.0005": {"title": "Empty", "full_text": []}}
    [(paper, rows)] = audit._unique(records)
    assert paper == "2112.0001"
    assert [r["text"] for r in rows] == [_ONE, _TWO]
    assert [r["meta"]["title"] for r in rows] == ["First", "First"]


@pytest.mark.parametrize("omit", [True, False])
def test_name_does_not_select_a_path_or_leak_targets(tmp_path, monkeypatch, omit):
    from kb.agent import runner

    papers = [f"2112.{i:04}" for i in range(1, 20)]
    goal = next(p for p in papers if hashlib.sha256(p.encode()).digest()[0] % 2)
    other = next(p for p in papers if not hashlib.sha256(p.encode()).digest()[0] % 2)

    def fake(prompt, **opts):
        prefix = "" if omit else 'In the paper "Winter survey", '
        assert prompt == prefix + "By how much? Who measured it?"
        assert opts == dict(db_dir=tmp_path, top_k=6, settings=None, query_scope="library",
                            external_supplement_mode="disabled")
        hits = [audit.qa.paragraphs(k, _record(""))[i] for k, i in ((other, 0), (goal, 0), (goal, 1))]
        return {"hits": hits, "answer": f"- {_ONE} [1].\n- {_TWO} [3].", "agent_trace": {"status": "done"}}

    monkeypatch.setattr(runner, "run_research_agent", fake)
    report = audit.evaluate({goal: _record("Winter survey"), other: _record("Measurements")}, tmp_path, without_title=omit)
    assert report["title_prefix"] is not omit
    assert report["papers"] == 2 and report["pairs"] == 1
    assert report["sources"] == dict(source_found=1, source_first=0, source_shown=1)
    assert report["results"]["found"] == dict(groups=2, both=1)
    assert report["results"]["sentence_shown"] == report["results"]["shown"] == dict(groups=1, both=0)


def test_reject_conflicting_source_and_paragraph():
    hit = audit.qa.paragraphs("2112.0001", _record("First"))[0]
    hit["meta"]["source_path"] = "2112.0002.md"
    with pytest.raises(ValueError, match="attribution"):
        audit._score(audit.LocalTurn([hit], {}), "2112.0001", [], [])
