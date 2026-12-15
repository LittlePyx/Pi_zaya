from __future__ import annotations

from types import SimpleNamespace

import fitz
import pytest

from kb.agent.table_passages import bind_table_passages
from kb.converter import tables
from kb.converter.post_processing import postprocess_markdown
from kb.converter.table_source_lines import keep_table_captions, simple_ruled_tables
from kb.evidence_tables import verified_table_row
from kb.table_index import table_chunks_from_markdown


def _page():
    return SimpleNamespace(rect=fitz.Rect(0, 0, 500, 730), has_table_hint=True, rotation=0,
                           get_drawings=lambda: [{"rect": fitz.Rect(100, y, 385, y)} for y in (110, 126, 184)])


def _cell(x, y, text, width=48):
    return {"bbox": [x, y-8, x+width, y+2], "spans": [{"text": text, "origin": [x, y], "size": 9}]}


def _data():
    items = [_cell(100, 99, "Table 3: Device benchmark", 174)]
    items.extend([_cell(190, 121, "Test Error"), _cell(260, 121, "# Params"), _cell(330, 121, "Time")])
    for i, values in enumerate((("Small", "1.13%", "2.99 M", "-"), ("Mid", "0.48%", "3.25 M", "O(N)"),
                                ("Large", "0.31%", "4.26 M", "O(N)"))):
        for x, label in zip((110, 190, 260, 330), values):
            line = _cell(x, 142+i*17, label)
            if x == 330:
                line["bbox"][3] += 6  # different glyph height, same baseline
            items.append(line)
    return {"blocks": [{"lines": items}]}


def test_blank_corner_and_hash_label_survive_index_and_bind_to_original_rows():
    (_, rows), = simple_ruled_tables(_page(), _data())
    assert rows[0] == ["", "Test Error", "# Params", "Time"]
    table = tables._table_rows_to_markdown(rows)
    md = postprocess_markdown("<!-- kb_page: 1 -->\n\nTable 3. Device benchmark\n\n" + table + "\n")
    assert md.count("|  | Test Error | # Params | Time |") == 1
    assert "## Params" not in md
    path = "library/benchmark/results.md"
    structured = table_chunks_from_markdown(md, source_path=path, schema_version=1)
    rows = [h for h in structured if h["meta"]["structured_kind"] == "table_row"]
    assert [h["meta"]["table_row_label"] for h in rows] == ["Small", "Mid", "Large"]
    assert all(h["meta"]["table_headers"][0] == "" for h in rows)
    source = {"text": md, "meta": {"page_start": 1, "page_end": 1, "source_path": path}}
    bound = bind_table_passages("Table 3 中 Mid 和 Large 的 test error 各是多少？比较两者的参数量。", [*rows, source])
    excerpts = [h["meta"].get("citation_plan_evidence_quote") for h in bound[:2]]
    assert excerpts == ["| Mid | 0.48% | 3.25 M | O(N) |", "| Large | 0.31% | 4.26 M | O(N) |"]
    assert all(verified_table_row(h, quote) for h, quote in zip(bound, excerpts))
    assert not verified_table_row(bound[0], excerpts[1])


@pytest.mark.parametrize("problem", ["no_caption", "ragged", "shift", "duplicate", "entered_corner", "body_span"])
def test_incomplete_or_inconsistent_grid_is_not_assigned_an_empty_header(problem):
    data = _data()
    rows = data["blocks"][0]["lines"]
    if problem == "no_caption":
        rows.pop(0)
    elif problem == "ragged":
        rows.pop(-1)
    elif problem == "shift":
        rows[-2] = _cell(272, 176, "4.26 M")
    elif problem == "duplicate":
        rows[-4] = _cell(110, 176, "Mid")
    elif problem == "entered_corner":
        rows.insert(1, _cell(103, 121, "Group", 116))
    else:
        rows.append(_cell(168, 153, "Merged cell", 110))
    assert not simple_ruled_tables(_page(), data)


def test_wrapping_paragraph_and_caption_keep_their_own_text():
    cap = SimpleNamespace(is_caption=True, bbox=(104, 62, 378, 101), text="Table 3: Device benchmark")
    table = SimpleNamespace(is_table=True, bbox=(100, 110, 385, 184))
    prose = SimpleNamespace(bbox=(10, 80, 379, 220))
    assert keep_table_captions([cap, prose, table]) == [cap, table, prose]
    middle = SimpleNamespace(bbox=(104, 102, 379, 108))
    assert keep_table_captions([cap, middle, table]) == [cap, middle, table]
    cap.text = "Figure 1. A diagram"
    assert keep_table_captions([cap, prose, table]) == [cap, prose, table]


def test_idle_time_cannot_change_which_table_strategies_run(monkeypatch):
    class Clock:
        wall = 0.
        cpu = 0.

        def perf_counter(self):
            return self.wall

        def thread_time(self):
            return self.cpu

    clock = Clock()
    monkeypatch.setattr(tables, "time", clock)
    calls = []
    raw = [["Choice", "Result"], ["Red", "3.15"], ["Blue", "4.5"]]

    def snapshot(page, kwargs, **unused):
        calls.append((kwargs["vertical_strategy"], kwargs["horizontal_strategy"]))
        clock.wall += idle + cpu
        clock.cpu += cpu
        if calls[-1] == ("text", "lines"):
            return [(fitz.Rect(100, 110, 385, 184), raw, None)]
        return []

    monkeypatch.setattr(tables, "_snapshot_page_tables", snapshot)
    for idle, cpu in ((0., 0.4), (12., 0.4), (0., 9.)):
        calls.clear()
        page = _page()
        page.get_drawings = lambda: []
        result = tables._extract_tables_by_layout(page, page_dict=_data())
        if cpu > 8:
            assert len(calls) == 1 and not result
        else:
            assert len(calls) == 3 and "| Blue | 4.5 |" in result[0][1]
