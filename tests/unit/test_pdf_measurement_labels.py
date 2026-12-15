from __future__ import annotations

import pytest

from kb.converter.models import TextBlock
from kb.converter.pdf_math_geometry import order_measurement_labels


def _blocks():
    return (
        TextBlock(text="r = 1.4 ± 0.2", is_math=True, bbox=(42, 206, 123, 221), max_font_size=10),
        TextBlock(text="(95 %, fitted data). (12)", bbox=(131, 203, 222, 224), max_font_size=10),
    )


def test_a_wrapped_interval_can_be_higher_than_its_formula():
    left, right = _blocks()
    pair = {(id(left), id(right))}
    higher_first = [right, left]
    assert order_measurement_labels(higher_first, pair) == [left, right]
    assert higher_first == [right, left]
    assert order_measurement_labels([left, right], pair) == [left, right]
    # Independent blocks and an intervening caption both break the relationship.
    assert order_measurement_labels(higher_first, set()) == higher_first
    rows = [right, TextBlock(bbox=(48, 200, 100, 220), text="Figure 5", is_caption=True), left]
    assert order_measurement_labels(rows, pair) == rows


@pytest.mark.parametrize("change", [
    {"text": "(A possible explanation). (12)"}, {"text": "(95 %, fitted data)."},
    {"bbox": (301, 203, 396, 224)}, {"bbox": (43, 203, 102, 224)}, {"bbox": (126, 169, 222, 190)},
    {"is_table": True}, {"heading_level": "[H3]"}, {"is_code": True}, {"is_caption": True},
])
def test_geometry_and_label_evidence_must_agree(change):
    left, right = _blocks()
    right = right.model_copy(update=change)
    rows = [right, left]
    assert order_measurement_labels(rows, {(id(left), id(right))}) == rows
