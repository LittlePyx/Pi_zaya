"""Drawing commands can extend far beyond visible ink."""
from __future__ import annotations

from types import SimpleNamespace

import fitz
import pytest

from kb.converter.clipped_paths import visible_paths
from kb.converter.framed_graphics import _small_unit
from kb.converter.vector_figures import _axis_grid


@pytest.mark.parametrize("rows", [1, 2])
def test_only_prose_at_risk_enables_clipping_and_nested_scissors_expire(monkeypatch, rows):
    page_box = fitz.Rect(0, 0, 400, 500)
    plot = fitz.Rect(25, 40, 210, 168)
    other = fitz.Rect(40, 24, 128, 120)
    large = fitz.Rect(30, 32, 220, 410)
    hidden = fitz.Rect(30, 205, 220, 410)
    paths = [
        dict(type="group", level=0), dict(type="clip", scissor=plot, level=1),
        dict(type="clip", scissor=other, level=2), dict(type="s", level=3, rect=large),
        dict(type="fs", level=2, rect=large), dict(type="f", level=2, rect=hidden),
        dict(type="s", level=1, rect=large),
    ]
    lines = [dict(bbox=(36, 240 + i * 12, 212, 250 + i * 12),
                  spans=[dict(text="A line of prose in a separate physical paragraph.")]) for i in range(rows)]
    monkeypatch.setattr("kb.converter.clipped_paths.get_pdf_text", lambda *_a, **_k: dict(blocks=[dict(lines=lines)]))
    page = SimpleNamespace(rect=page_box, get_drawings=lambda *, extended: paths)
    boxes = [p["rect"] for p in visible_paths(page)]
    assert boxes == ([large & plot & other, large & plot, large] if rows == 2 else [large, large, hidden, large])
    assert paths[3]["rect"] == large
    page.get_drawings = lambda: paths[-1:]
    assert list(visible_paths(page)) == paths[-1:]


def test_an_extra_scale_must_have_a_tiny_rotated_exponent():
    area = fitz.Rect(2, 3, 40, 135)
    row = dict(bbox=tuple(area), spans=[dict(text="km", size=7), dict(text="2", size=4)])
    data = dict(blocks=[dict(lines=[row])])
    assert not _small_unit(data, area)
    row["dir"] = (1, 0)
    assert not _small_unit(data, area)
    row["dir"] = (0, -1)
    assert _small_unit(data, area)
    assert not _small_unit(data, area + (0, 0, 0, -1))
    row["spans"][-1]["size"] = 5
    assert not _small_unit(data, area)


def test_only_a_fully_accounted_for_axis_grid_can_be_a_spurious_table():
    area = fitz.Rect(2, 3, 200, 155)
    panel = SimpleNamespace(clip=area)
    table = fitz.Rect(12, 10, 195, 140)
    md = "| height · 0 · 20 · 40 · 60 · 80 · 100 · branch · width · total |\n| --- |"
    labels = [(fitz.Rect(6, 24, 12, 82), "height"), (fitz.Rect(112, 40, 175, 58), "branch width total")]
    labels.extend((fitz.Rect(22+x, 132, 34+x, 142), str(x*2//3)) for x in range(0, 151, 30))
    assert _axis_grid(panel, table, md, labels)
    assert not _axis_grid(panel, table, md, labels + [(area, "Table 8")])
    assert not _axis_grid(panel, table, md.replace("60", "80"), labels)
    assert not _axis_grid(panel, table, md + "\n| different data |", labels)
    assert not _axis_grid(panel, table, md, labels[1:])
    labels[-1][0].x0 += 4
    assert not _axis_grid(panel, table, md, labels)
