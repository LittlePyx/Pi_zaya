from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kb.converter.page_table_calibration import calibrate_page_tables
from kb.converter.table_header_grid import header_grid
from kb.converter.table_horizontal_headers import horizontal_header_grids
from kb.converter.tables import _extract_tables_by_layout

fitz = pytest.importorskip("fitz")

_BODY = "| A | 0.52 | 0.40 |\n| B | 0.55 | 0.42 |\n"
_HEAD = "| Model | Test / AUC | Test / F1 |\n| --- | --- | --- |\n"
_BROKEN = "| Model | Test |  |\n| --- | --- | --- |\n|  | AUC | F1 |\n" + _BODY
_MARK = "<!-- kb_page: 7 -->\n"
_REPLY = _HEAD + _BODY.splitlines()[0]


@pytest.fixture
def page():
    with fitz.open() as doc:
        page = doc.new_page(width=410, height=300)
        page.insert_text((35, 38), "Table 1. Checks")
        for y in (50, 90, 110, 130):
            page.draw_line((30, y), (330, y))
        page.draw_line((130, 70), (330, 70))
        for x in (30, 130, 230, 330):
            page.draw_line((x, 70 if x == 230 else 50), (x, 130))
        for x, y, s in [(35, 74, "Model"), (210, 64, "Test"), (165, 83, "AUC"), (265, 83, "F1"),
                        (35, 103, "A"), (165, 103, "0.52"), (265, 103, "0.40"),
                        (35, 123, "B"), (165, 123, "0.55"), (265, 123, "0.42")]:
            page.insert_text((x, y), s, fontsize=9)
        yield page


def _process(page, md, *, reply=_REPLY, mode="full_llm", model="qwen4-max", enabled=True, error=""):
    worker = SimpleNamespace(call_llm_page_to_markdown=Mock(return_value=reply), get_last_vl_error_code=lambda: error)
    cfg = SimpleNamespace(detect_tables=True, llm=SimpleNamespace(model=model), llm_repair=enabled)
    result = calibrate_page_tables(SimpleNamespace(cfg=cfg, llm_worker=worker), page, md,
                                   page_index=6, total_pages=9, speed_mode=mode)
    return result, worker.call_llm_page_to_markdown


def test_merged_rows_and_columns_follow_real_boxes(page):
    assert _extract_tables_by_layout(page)[0][1].strip() == (_HEAD + _BODY).strip()
    table = page.find_tables().tables[0]
    cells = [SimpleNamespace(cells=list(r.cells)) for r in table.rows]
    raw = table.extract()
    # An unknown second header is not evidence of a horizontal span.
    cells[0].cells[1] = (130, 50, 190, 70)
    assert header_grid(SimpleNamespace(rows=cells, bbox=table.bbox), raw) is None
    cells[0].cells[1] = (130, 50, 330, 70)
    raw[1][0] = "conflicting"
    assert header_grid(SimpleNamespace(rows=cells, bbox=table.bbox), raw) is None


def test_verify_only_the_header_crop_with_no_rewriting_from_model(page):
    text = _MARK + _BROKEN.replace("0.52", "0. | 52")
    result, call = _process(page, text)
    assert result == _MARK + _HEAD + _BODY
    assert call.call_count == 1
    png = fitz.Pixmap(call.call_args.args[0])
    assert (png.width, png.height) == (900, 180)
    assert call.call_args.kwargs["page_number"] == 6
    assert call.call_args.kwargs["speed_mode"] == "full_llm"


@pytest.mark.parametrize("reply", [None, "", _REPLY.replace("0.52", "0.54"),
                                   _REPLY.replace("F1", "F2"), _REPLY + "\n<!-- kb_page: 88 -->"])
def test_conflicting_or_empty_vision_reply_preserves_whole_table(page, reply):
    out, call = _process(page, _BROKEN, reply=reply)
    assert out == _BROKEN and call.call_count == 1


@pytest.mark.parametrize("kwargs", [{"mode": "normal"}, {"mode": "ultra_fast"}, {"mode": "no_llm"},
                                    {"model": "other"}, {"enabled": False}])
def test_physical_repair_has_no_implicit_model_selection(page, kwargs):
    result, call = _process(page, _BROKEN, **kwargs)
    assert result == _HEAD + _BODY and call.call_count == 0


@pytest.mark.parametrize("md", [_BROKEN.replace("0.55", "0.56"), _BROKEN.replace("AUC", "AUC (ms)"),
                                _HEAD + _BODY, _BROKEN + "\n" + _BROKEN, "~~~\n" + _BROKEN + "~~~",
                                _BROKEN.replace("| A |", "| <!-- kb_page: 8 --> |")])
def test_unrelated_ambiguous_or_healthy_tables_do_not_call_vision(page, md):
    out, call = _process(page, md)
    assert out == md and call.call_count == 0


def test_do_not_retry_after_circuit_failure(page):
    result, call = _process(page, _BROKEN, error="circuit_open")
    assert result == _BROKEN and call.call_count == 0


@pytest.mark.parametrize("missing", [False, True])
def test_repeated_subcolumns_need_complete_row_alignment(missing):
    with fitz.open() as doc:
        p = doc.new_page(width=400, height=220)
        p.insert_text((30, 35), "Table 1. Scores")
        for y in (40, 72, 110):
            p.draw_line((30, y), (350, y))
        for x, y, t in [(45, 59, "Method"), (144, 53, "One"), (264, 53, "Two")]:
            p.insert_text((x, y), t, fontsize=8)
        for y, row in [(66, ("AUC", "F1", "AUC", "F1")), (84, ("12", "31", "42", "73")),
                       (100, ("17", "32", "43", "72"))]:
            if y > 70:
                p.insert_text((45, y), "A" if y == 84 else "B", fontsize=8)
            for i, cell in enumerate(row):
                if not (missing and i == 3 and y == 100):
                    p.insert_text((115 + 60 * i, y), cell, fontsize=8)
        if missing:
            assert horizontal_header_grids(p) == []
        else:
            assert "| Method | One / AUC | One / F1 | Two / AUC | Two / F1 |" in _extract_tables_by_layout(p)[0][1]


@pytest.mark.parametrize("fault", ["", "parent", "label", "duplicate", "misaligned", "missing", "numeric"])
def test_unequal_groups_need_independent_header_and_data_alignment(fault, monkeypatch):
    with fitz.open() as doc:
        p = doc.new_page(width=390, height=260)
        p.insert_text((30, 33), "Table 1. Scores")
        for y in (40, 70, 115):
            p.draw_line((30, y), (340, y))

        def word(center, y, text):
            x = center - fitz.get_text_length(text, fontsize=8) / 2
            p.insert_text((x, y), text, fontsize=8)

        word(65, 52, "Model")
        word(130, 52, "2" if fault == "numeric" else "Loss")
        word(225 if fault == "parent" else 250, 52, "Score")
        for y, cells in [
            (65, ["Base", "New" if fault == "label" else "Base", "Tuned", "Tuned" if fault == "duplicate" else "Raw"]),
            (83, ["0.0107", "25.4", "26.0", "23.5"]),
            (98, ["0.0098", "26.1", "26.8", "24.9"]),
        ]:
            if y > 70:
                word(65, y, "North" if y == 83 else "South")
            for i, cell in enumerate(cells):
                last = i == 3 and y == 98
                if last and fault == "missing":
                    continue
                word(130 + 60 * i - (23 if last and fault == "misaligned" else 0), y, cell)
        if fault:
            assert horizontal_header_grids(p) == []
        else:
            # Even when no native strategy returns a candidate, the original
            # words and three horizontal rules can establish all five columns.
            monkeypatch.setattr("kb.converter.tables._snapshot_page_tables", lambda *a, **kw: [])
            (_, table), = _extract_tables_by_layout(p)
            assert table.splitlines()[0] == "| Model | Loss / Base | Score / Base | Score / Tuned | Score / Raw |"
            assert "| North | 0.0107 | 25.4 | 26.0 | 23.5 |" in table
            assert "| South | 0.0098 | 26.1 | 26.8 | 24.9 |" in table
