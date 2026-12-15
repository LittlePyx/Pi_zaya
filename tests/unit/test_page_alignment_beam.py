from __future__ import annotations

from collections import Counter
from random import Random

import pytest

from kb.converter.page_alignment_beam import _advance, select_page_path


def _reference_step(states, candidates, page, limit, per_count):
    """Expand all paths, then stable-sort and apply both budgets."""
    expanded = list(states)
    for matches, score, last, path in states:
        for index, rare, offset in candidates:
            if index > last:
                expanded.append((matches + 1, score + rare * 4.0 - offset * 0.4, index, path + ((page, index),)))
    if len(expanded) <= limit:
        return expanded
    counts = Counter()
    result = []
    for state in sorted(expanded, key=lambda item: (-item[0], -item[1], item[2])):
        if counts[state[0]] < per_count:
            result.append(state)
            counts[state[0]] += 1
        if len(result) == limit:
            break
    return result


@pytest.mark.parametrize(("limit", "per_count"), [(1, 1), (4, 2), (11, 3), (20, 20), (300, 80)])
def test_each_step_matches_exhaustive_pruning_including_ties_and_skips(limit, per_count):
    rng = Random(607)
    states = [(0, 0.0, -1, ())]
    cases = [[]]
    for page in range(2, 26):
        positions = sorted(rng.sample(range(1, 75), rng.randrange(25)))
        candidates = [(index, rng.choice((2, 3, 3, 4)), rng.choice((0, 1, 4, 11, 40))) for index in positions]
        if page % 7 == 0:
            candidates = []
        cases.append(candidates)
        expected = _reference_step(states, candidates, page, limit, per_count)
        states = _advance(states, candidates, page, limit, per_count)
        assert states == expected
    best = max(states, key=lambda item: (item[0], item[1], -item[2]))
    assert select_page_path(cases, limit=limit, per_count=per_count) == best[3]


def test_no_bucket_cap_at_threshold_and_skips_win_equivalent_paths():
    first = [(0, 0.0, -1, ())]
    candidates = [(2, 3, 0), (7, 3, 0)]
    unpruned = _advance(first, candidates, 2, limit=3, per_count=1)
    assert len(unpruned) == 3
    # With a second occurrence at exactly the same offset, keep the earlier page.
    pruned = _advance(unpruned, [(2, 3, 0)], 3, limit=3, per_count=1)
    assert pruned == [(1, 12.0, 2, ((2, 2),)), first[0]]


def test_no_anchors_and_skipping_an_unmatched_page():
    assert select_page_path([[], []], limit=300, per_count=80) == ()
    choices = [[], [(30, 4, 41)], [(15, 3, 0)], [(18, 2, 40)], [(40, 6, 4)]]
    assert select_page_path(choices, limit=300, per_count=80) == ((3, 15), (4, 18), (5, 40))


@pytest.mark.parametrize("full_at_first_width", [True, False])
def test_alignment_falls_back_until_all_pages_are_matched(tmp_path, monkeypatch, full_at_first_width):
    import fitz

    from kb.converter import quality_repair as qr

    pdf = tmp_path / "alignment.pdf"
    with fitz.open() as doc:
        for _ in range(3):
            doc.new_page()
        doc.save(pdf)

    calls = []
    complete = {1: 0, 2: 80, 3: 160}

    def offsets(_tokens, pages, width):
        assert len(pages) == 3
        calls.append(width)
        return complete if full_at_first_width or len(calls) > 1 else {1: 0, 2: 78}

    monkeypatch.setattr(qr, "_select_page_alignment_offsets", offsets)
    result = qr._page_marker_offsets_from_pdf_text("sample " * 40, pdf, snap_to_line_start=False)
    assert result == complete
    assert calls == list(qr.PAGE_ALIGNMENT_NGRAMS[:1 if full_at_first_width else 2])
