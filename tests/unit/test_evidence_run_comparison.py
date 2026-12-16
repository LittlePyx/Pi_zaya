"""Validate counts on the same target set, including strict sentence denominators."""
from __future__ import annotations

from copy import deepcopy

import pytest

from tools.research_qa.compare_evidence_runs import compare


def _report(shown=(0, 1)):
    raw = {"found": [1, 1], "shown": list(shown), "sentence_eligible": [0, 1], "sentence_found": [0, 1],
           "sentence_preview": [0, 1], "sentence_shown": [0, shown[1]]}
    result = {k: {"groups": sum(v), "both": int(all(v))} for k, v in raw.items()}
    return {"papers": 1, "eligible_questions": 1, "eligible_pairs": 0, "selection_sha256": "3" * 64,
            "sentence_sha256": "1" * 64, "results": {"single": result, "paired": result},
            "details": {"example": {"single": raw, "paired": raw}}}


def test_unchanged_total_can_conceal_a_gain_and_a_loss():
    result = compare(_report(), _report((1, 0)))["changes"]["paired"]
    assert result["shown"]["questions"] == {
        "total": 2, "before": 1, "after": 1, "gained": 1, "lost": 1,
        "missed_at": {"shown": 1}, "lost_at": {"shown": 1},
    }
    assert result["shown"]["pairs"]["total"] == 1
    assert result["sentence_shown"]["questions"]["total"] == 1
    assert result["sentence_shown"]["pairs"]["total"] == 0
    assert result["sentence_shown"]["questions"]["lost_at"] == {"sentence_shown": 1}


def test_independent_page_anchor_loss_is_distinct_from_a_missing_paragraph():
    scores = {2: dict(found=1, shown=1, visible=1), 1: dict(found=1, shown=1, visible=1)}
    summary = {k: {"groups": 2, "both": 1} for k in scores[1]}
    a = dict(dataset="qasa", selection_sha256="0" * 64, corpus_sha256="1" * 64, pair_ids={"paper": [1, 2]},
             papers=1, eligible_papers=1, pairs=1, questions=2, details={"paper": dict(paired=scores, single=scores, all=scores)},
             results=dict(paired=summary, single=summary, all=summary))
    b = deepcopy(a)
    b["details"]["paper"]["paired"][1]["visible"] = 0
    b["results"]["paired"]["visible"].update(groups=1, both=0)
    result = compare(a, b)["changes"]
    assert result["paired"]["visible"]["pairs"]["lost"] == 1
    assert result["paired"]["visible"]["questions"]["lost_at"] == {"visible": 1}
    assert "pairs" not in result["all"]["visible"]
    b["pair_ids"]["paper"].reverse()
    with pytest.raises(ValueError):
        compare(a, b)


@pytest.mark.parametrize("fault", ["missing", "summary", "stage", "questions", "sentences", "wrong-paper", "pair", "third"])
def test_cannot_compare_different_questions_or_hide_missing_rows(fault):
    a, b = _report(), _report()
    if fault == "missing":
        b["details"] = {}
    elif fault == "summary":
        b["results"]["paired"]["shown"]["groups"] += 1
    elif fault == "stage":
        b["details"]["example"]["paired"]["found"][1] = 0
    elif fault == "questions":
        b["selection_sha256"] = "2" * 64
    elif fault == "sentences":
        b["sentence_sha256"] = "2" * 64
    elif fault == "wrong-paper":
        b["details"]["other"] = b["details"].pop("example")
    elif fault == "third":
        b["third_pair"] = True
    else:
        b["second_pair"] = True
    with pytest.raises(ValueError):
        compare(a, b)
