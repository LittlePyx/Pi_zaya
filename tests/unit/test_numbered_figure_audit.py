from __future__ import annotations

import pytest

from tools.research_qa.audit_numbered_figures import _match, _score, _totals


_PATHS = {"doc": "papers/doc.md"}
_OWNERS = {"doc": (5, "theuppertraceisamorediff")}
_LABEL = "**Figure 17.** The upper trace is a more difficult example."
_HIT = {"text": _LABEL, "meta": {"source_path": _PATHS["doc"], "page_start": 5, "page_end": 5}}


def test_do_not_score_a_hidden_caption_heading_or_another_number():
    turn = {"hits": [_HIT], "agent_trace": {"status": "done"}, "answer": "## " + _LABEL}
    row = _score(turn, _OWNERS, _PATHS, "17", "doc")
    assert row["found"] == row["quoted"] == ["doc"] and not row["shown"] and not row["lead"]
    turn["answer"] = "- " + _LABEL + " [1]."
    row = _score(turn, _OWNERS, _PATHS, "17", "doc")
    assert row["lead"] and _totals([row])["shown"] == 1
    for text in (_LABEL.replace("17", "17a"), _LABEL.replace("upper", "bottom"), _LABEL.replace("17", "7")):
        assert not _match(_HIT, text, "17", _OWNERS, _PATHS)


@pytest.mark.parametrize("damage", [{"source_path": "other/doc.md"}, {"page_start": 4}, {"page_end": 6}])
def test_same_stem_or_a_page_range_cannot_replace_the_source(damage):
    hit = dict(_HIT, meta={**_HIT["meta"], **damage})
    assert not _match(hit, _LABEL, "17", _OWNERS, _PATHS)
