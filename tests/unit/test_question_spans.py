"""Several answers must survive the actual citation renderer in source order."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.agent.local_passage import prepare_local_passages
from kb.agent.question_spans import combine_spans
from kb.agent.tools import _extract_readable_evidence_sentence
from kb.evidence_page_spans import PageSpan
from kb.excerpt_boundaries import MAX_PREVIEW, displayed_excerpt

_METHOD = "We fuse the two branches with a learned gate."
_SETUP = "The model was trained with a learning rate of 0.001."
_RESULT = "The measured error was 3.2% on the test split."
_QUERY = "两个分支如何融合？学习率是多少？测试集上的误差是多少？"


def _hit(text, **meta):
    return {"text": text, "score": 3.1, "meta": {
        "page_start": 3, "page_end": 3, "source_path": "paper.md", "chunk_id": "c1", **meta,
    }}


def _span(text, sentence):
    start = text.index(sentence)
    return PageSpan(start, start + len(sentence))


def test_every_question_order_keeps_all_sentences_and_the_same_literal_anchor():
    excerpt = _METHOD + "  " + _SETUP + "\n" + _RESULT
    text = "Other observations were recorded. " + excerpt + " Another model failed."
    hit = _hit(text)
    snapshot = deepcopy(hit)
    for order in permutations((_METHOD, _SETUP, _RESULT)):
        bounds = [_span(text, sentence) for sentence in order]
        combined = combine_spans(hit, bounds, "")
        assert combined == _span(text, excerpt)
        pinned = {**hit, "_page_span": combined, "meta": {**hit["meta"], "local_excerpt_joined": True}}
        preview, = prepare_local_passages([pinned], _QUERY, [_QUERY], [])
        assert preview["text"] == text and preview["score"] == hit["score"]
        assert "_page_span" not in preview
        assert displayed_excerpt(excerpt, preview["meta"]) == excerpt
        assert _extract_readable_evidence_sentence(preview) == " ".join(excerpt.split()).rstrip(".")
        assert hit == snapshot


def test_existing_preview_and_previously_pinned_span_both_survive():
    text = " ".join((_METHOD, _SETUP, _RESULT))
    hit = {**_hit(text), "_page_span": _span(text, _RESULT)}
    assert combine_spans(hit, [_span(text, _SETUP)], _METHOD) == PageSpan(0, len(text))
    assert combine_spans(_hit(text), [_span(text, _METHOD), _span(text, _RESULT)], "") == PageSpan(0, len(text))
    same = _span(text, _SETUP)
    assert combine_spans(_hit(text), [same, same], "") == same


def test_chinese_and_boundary_preview_length():
    start, end = "用门控融合两个分支。", "测试误差为百分之三。"
    assert combine_spans(_hit(start + end), [_span(start + end, end)], start) == PageSpan(0, len(start + end))
    for size in (MAX_PREVIEW, MAX_PREVIEW + 1):
        text = "A" * (size - 2 - len(_SETUP)) + ". " + _SETUP
        expected = PageSpan(0, size) if size == MAX_PREVIEW else None
        assert combine_spans(_hit(text), [_span(text, _SETUP)], text.split(" ")[0]) == expected


@pytest.mark.parametrize("between", [
    "\n<!-- kb_page: 4 -->\n", "\n\n", "\n## Training\n", "\nMethods\n", "\n4. Results\n",
    " 3.1 Training setup. ", "\n**Implementation details**\n", "\nCondition | Score\n",
    "\n| Metric | Score |\n", "\n![model](plot.png)\n", "\n$$\nx=y\n$$\n", "\nFigure 1. ", " Table IV: ",
    " Additional results follow. Further details are elsewhere. ",
])
def test_never_bridge_boundaries_or_elide_intervening_sentences(between):
    text = _METHOD + between + _RESULT
    assert combine_spans(_hit(text), [_span(text, _RESULT)], _METHOD) is None


@pytest.mark.parametrize("meta", [
    {"page_end": 4}, {"page_start": None}, {"evidence_ready": False}, {"local_table_row": True},
    {"heading_path": "References"}, {"citation_plan_evidence_quote": _METHOD}, {"local_phrase_match": True},
    {"structured_kind": "table"}, {"excerpt_right_clipped": True}, {"local_excerpt_gaps": [[7, 32]]},
])
def test_fixed_or_fragmentary_evidence_is_untouched(meta):
    text = _METHOD + " " + _SETUP
    assert combine_spans(_hit(text, **meta), [_span(text, _SETUP)], _METHOD) is None


def test_invalid_or_ambiguous_intervals_fail_closed():
    text = _METHOD + " " + _SETUP
    hit = _hit(text)
    for invalid in (PageSpan(-1, 1), PageSpan(0, len(text) + 1), PageSpan(0, 0),
                    PageSpan(3, len(_METHOD)), PageSpan(0, text.index("0.001") + 2)):
        assert combine_spans(hit, [invalid], _METHOD) is None
    assert combine_spans(hit, [], _METHOD) is None
    assert combine_spans(hit, [_span(text, _METHOD)], _RESULT) is None
    assert combine_spans(_hit(text + " " + _SETUP), [_span(text, _METHOD)], _SETUP) is None
    assert combine_spans(_hit(text[:-1]), [PageSpan(0, len(text) - 1)], "") is None
