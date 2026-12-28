"""Detect swaps hidden by aggregate recall and guard against mismatched samples."""
from __future__ import annotations

import pytest

from tools.research_qa.compare_chinese_triples import ORDERS, STAGES, compare, summarize


def _report(visible):
    details = {"p01": {order: {stage: [1, 1, 1] for stage in STAGES} for order in ("single", *ORDERS)}}
    details["p01"]["321"]["shown"] = visible
    return {"papers": 1, "pages": 5, "source_digest": "a" * 64, "questions_digest": "b" * 64,
            "details": details, "totals": {k: summarize(details, k) for k in STAGES}}


def test_net_zero_still_reports_both_original_goal_ids():
    delta = compare(_report([1, 1, 0]), _report([0, 1, 1]))
    assert delta["before"] == delta["after"]
    assert delta["changes"]["shown"] == {"lost": [["p01", "321", 1]], "gained": [["p01", "321", 3]]}


@pytest.mark.parametrize("key", ["source_digest", "questions_digest", "pages", "totals"])
def test_refuse_mixed_audits_or_stale_totals(key):
    old = _report([1, 0, 0])
    with pytest.raises(ValueError):
        compare(old, {**old, key: {"pages": 4, "totals": {}}.get(key, "c" * 64)})


@pytest.mark.parametrize("malformed", [None, [1, 1], [0, 1, 2], [True, 1, 0]])
def test_refuse_missing_or_malformed_goals(malformed):
    old = _report([0, 1, 0])
    new = _report([1, 1, 1])
    if malformed is None:
        del new["details"]["p01"]["213"]
    else:
        new["details"]["p01"]["213"]["found"] = malformed
    with pytest.raises(ValueError):
        compare(old, new)
