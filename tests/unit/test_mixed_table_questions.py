"""A standalone dataset question must never overwrite table evidence."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.agent import mixed_table_questions as mixed
from kb.agent.local_passage import prepare_local_passages
from kb.evidence_tables import verified_table_row

_METHOD = "模块通过哪些特征实现空间融合？"
_TABLE = "表 2 中 Delta 的延迟为多少毫秒？"
_DATA = "Atlas 包含多少幅图像，使用什么设备采集？"
_QUERY = _METHOD + _TABLE + _DATA
_COUNT = "The Atlas dataset contains 420 images captured with a mobile camera."
_WEAK = "The original images are selected from the Atlas dataset."
_PROSE = "Table 2 indicates a shorter delay for the second sensor."
_ROW = "| Delta | 3.1 |"
_GRID = "Table 2: Sensor measurements.\n| Sensor | Delay |\n|---|---|\n" + _ROW


def _hit(cid, text, **meta):
    return {"id": cid, "score": 0.4, "text": text, "meta": {
        "page_start": 2, "page_end": 2, "chunk_id": cid, "source_path": "paper.md", **meta,
    }}


def _hits(background=_WEAK):
    row = _hit("row", _GRID, local_table_row=True, structured_kind="table_row", table_number="2",
               table_row_label="Delta", table_block_id="tab-2", table_row_index=1,
               table_caption="Table 2: Sensor measurements.", table_headers=["Sensor", "Delay"],
               citation_plan_evidence_quote=_ROW)
    prose = _hit("prose", _PROSE, local_table_prose="2", citation_plan_evidence_quote=_PROSE)
    return [row, prose, _hit("context", background), *[
        _hit(str(i), "We discuss several additional findings in this section.") for i in range(3)
    ]]


def _merge(monkeypatch, tmp_path, proposals, query=_QUERY, background=_WEAK):
    rows = _hits(background)
    before = deepcopy((rows, proposals))
    calls = []

    def lookup(part, *args):
        calls.append(part.text)
        return [(hit, hit["text"]) for hit in proposals]

    monkeypatch.setattr(mixed, "_passages", lookup)
    result = mixed.merge_table_questions(query, rows, None, tmp_path, 6, [])
    assert len(result) == 6 and before == (rows, proposals)
    assert all(result[i] is rows[i] for i in (0, 1, 3, 4, 5))
    return rows, result, calls


def test_mixed_lookup_retains_verified_row_column_and_prose_in_all_orders(monkeypatch, tmp_path):
    heading = "4 Experiments\n4.1 Data Collection\n"
    for order in permutations([_METHOD, _TABLE, _DATA]):
        query = "".join(order)
        rows, result, calls = _merge(monkeypatch, tmp_path, [_hit("new", heading + _COUNT)], query)
        assert calls == [_DATA[:-1]] and result[2]["id"] == "new"
        assert verified_table_row(rows[0], _ROW) == verified_table_row(result[0], _ROW) is not None
        prepared = prepare_local_passages(result, query, [], [])
        assert prepared[2]["meta"]["local_evidence_excerpt"] == _COUNT
        assert prepared[2]["text"] == heading + _COUNT


@pytest.mark.parametrize("text", [
    "Atlas is evaluated on Orion which contains 32 images.",
    "Atlas-X contains 32 images collected in the same scene.",
    "The Atlas dataset contains 420 models applied to the images.",
    "The Atlas dataset may contain 32 images captured with a phone.",
    "Contrary to earlier work, we do not assume\n" + _COUNT,
    "A label in Table 2 indicates the sample size. " + _COUNT,
    _COUNT + " " + _COUNT,
])
def test_require_single_subject_unit_and_whole_sentence(monkeypatch, tmp_path, text):
    rows, result, _ = _merge(monkeypatch, tmp_path, [_hit("new", text)])
    assert result is rows


@pytest.mark.parametrize("proposal", [
    [_hit("new", _COUNT, source_path="elsewhere.md")],
    [_hit("new", _COUNT, page_end=3)],
    [_hit("new", _COUNT, structured_kind="table_metric")],
    [_hit("new", _COUNT, evidence_ready=False)],
    [_hit("context", _COUNT)],
    [_hit("a", _COUNT), _hit("b", _COUNT.replace("420", "900"))],
])
def test_same_page_ordinary_and_unambiguous_only(monkeypatch, tmp_path, proposal):
    rows, result, _ = _merge(monkeypatch, tmp_path, proposal)
    assert result is rows


@pytest.mark.parametrize("background", [
    _WEAK + " The measured delay was 80 ms.",
    "We evaluated on 35 images from the Atlas dataset.",
    "We evaluated on 2019 images from the Atlas dataset.",
    _COUNT,
    _WEAK + " As shown in Table 2, the sensor is fast.",
    _WEAK + "\n| Output | Sensor |",
])
def test_never_replace_table_or_existing_number(monkeypatch, tmp_path, background):
    rows, result, calls = _merge(monkeypatch, tmp_path, [_hit("new", _COUNT)], background=background)
    assert result is rows and calls == []


@pytest.mark.parametrize("query", [
    "按顺序回答，" + _QUERY,
    _METHOD + _TABLE + "它的图像有多少幅？",
    "表 3 的比较方法是什么？" + _TABLE + _DATA,
    _METHOD + _TABLE + "Atlas 和 Orion 各包含多少张图像？",
])
def test_no_dependent_or_competing_lookup(monkeypatch, tmp_path, query):
    rows, result, calls = _merge(monkeypatch, tmp_path, [_hit("new", _COUNT)], query)
    assert result is rows and calls == []


def test_optional_lookup_failure_retains_existing_hits(monkeypatch, tmp_path):
    def fail(*args):
        raise TimeoutError()

    monkeypatch.setattr(mixed, "_passages", fail)
    hits = _hits()
    assert mixed.merge_table_questions(_QUERY, hits, None, tmp_path, 6, []) is hits
