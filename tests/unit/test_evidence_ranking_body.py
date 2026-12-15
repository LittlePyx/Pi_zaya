from __future__ import annotations

from copy import deepcopy

import pytest

from kb.evidence_coverage import ranking_body
from kb.evidence_priorities import regional_scores
from kb.evidence_questions import question_parts
from kb.multi_evidence_retrieval import diversify_evidence
from kb.table_index import table_value_text

_QUERY = "How does active optical calibration reduce drift? What is the detector sampling rate?"
_HEADING = "Active optical calibration reduces drift. Detector sampling rate"


def _row(i, text, **kwargs):
    return dict(text=text, meta=dict(source_path="source.md", chunk_id=str(i), **kwargs), score=6-i)


def _indexed(kind, value):
    return _row(1, f"Table 3. {_HEADING}. Benchmark. {value}", structured_kind=kind, heading_path=_HEADING,
                table_caption="Benchmark.", table_number=3)


def test_titles_and_lookup_prefixes_do_not_win_an_independent_question():
    hits = [
        _row(0, "Detector sampling rate was 64 Hz."),
        _indexed("table_row", "Row field 1: Red. Color = Red"),
        _row(2, _HEADING, heading_path="Review / Supplementary Materials / References"),
        _row(3, "# " + _HEADING),
        _row(4, "We use active optical calibration to reduce drift in dark conditions."),
    ]
    previous = deepcopy(hits)
    assert diversify_evidence(_QUERY, hits, top_k=2) == [0, 4, 1, 2, 3]
    scores = regional_scores(question_parts(_QUERY), hits, [{}, {}])
    assert scores[0][1] > 0 and scores[4][0] > 0
    assert scores[1:4] == [[0, 0]] * 3
    assert hits == previous


@pytest.mark.parametrize("kind", ["table_metric", "table_row"])
def test_keep_actual_metrics_and_explicit_table_queries(kind):
    value = "Detector sampling rate: Blue = 128 Hz"
    row = _indexed(kind, value)
    assert ranking_body(row, _QUERY) == value
    for prompt in ("Show Table 3", "Table3 values", "查看表 3", "逐行列出对应数值", "What about the second row?"):
        assert ranking_body(row, prompt) == row["text"]
    # Already bound to literal Markdown, no synthetic prefix to discard.
    literal = "| Blue | 128 Hz |"
    assert table_value_text(literal, row["meta"]) == literal
    assert table_value_text(row["text"], {**row["meta"], "table_number": "invalid"}) == row["text"]


@pytest.mark.parametrize("heading", [
    "Bibliography", "A / References", "A / Supplementary references", "A / 参考文献", "Works cited",
])
def test_only_the_actual_bibliography_section_is_ineligible_for_prose_priority(heading):
    item = _row(0, "Sensor calibration. 2021, Vol. 4, pp. 120–134.", heading_path=heading)
    assert ranking_body(item, _QUERY) == ""
    assert ranking_body(item, "Which works are cited in this study?") == item["text"]
    assert ranking_body(item, "参考文献中有哪些题录？") == item["text"]
    item["meta"]["heading_path"] += " / Supplementary Methods"
    assert ranking_body(item, _QUERY) == item["text"]
    item["text"] = "# Heading\nBody"
    assert ranking_body(item, _QUERY) == item["text"]
