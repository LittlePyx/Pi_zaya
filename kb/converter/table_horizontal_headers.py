"""Recover repeated subcolumns in three-rule tables without vertical boundaries."""

from __future__ import annotations

from typing import Any

from kb.pdf_page_access import get_pdf_text

from .table_header_grid import HeaderGrid, _UNSAFE, _VALUE

_Word = tuple[float, float, str]


def _three_rules(page: Any):
    # Both line segments and filled hairline rectangles occur in vector PDFs.
    rules: list[tuple[float, float, float]] = []
    for drawing in page.get_drawings():
        rect = drawing["rect"]
        if rect.width >= 90 and 0 <= rect.height <= 2:
            rules.append((rect.x0, rect.x1, (rect.y0 + rect.y1) / 2))
            if len(rules) > 128:
                return
    rules.sort(key=lambda r: r[2])
    for i, (left, right, top) in enumerate(rules):
        matching = [y for x0, x1, y in rules[i + 1:]
                    if abs(left - x0) <= 2 and abs(right - x1) <= 2 and y > top + 2]
        if len(matching) < 2:
            continue
        middle, bottom = matching[:2]
        if 14 <= middle - top <= 54 and 16 <= bottom - middle <= 450:
            yield left, top, right, middle, bottom


def _rows(words: list[_Word]) -> list[list[_Word]]:
    rows: list[list[_Word]] = []
    for word in sorted(words, key=lambda w: w[1]):
        if not rows or word[1] - rows[-1][0][1] > 2:
            rows.append([])
        rows[-1].append(word)
    return [sorted(r) for r in rows]


def _match(words: list[_Word], box: tuple[float, ...]) -> HeaderGrid | None:
    left, top, right, middle, bottom = box
    found = [(x, y, s) for x, y, s in words if left < x < right and top < y < bottom]
    if any(_UNSAFE.search(s) or len(s) > 96 for _, _, s in found):
        return None
    headers = _rows([w for w in found if w[1] < middle])
    body = _rows([w for w in found if w[1] > middle])
    if not 2 <= len(headers) <= 3 or not 2 <= len(body) <= 250:
        return None
    # A row label can sit on the first, middle or final header baseline.
    leaves = headers[-1]
    if _VALUE.fullmatch(body[0][0][2]):
        return None
    numeric = [w for w in body[0] if _VALUE.fullmatch(w[2])]
    count = len(numeric)
    if not 4 <= count <= 30 or len(leaves) not in (count, count + 1):
        return None
    leaves = leaves[-count:]
    pitch = min(b[0] - a[0] for a, b in zip(leaves, leaves[1:]))
    if pitch < 10:
        return None
    names = [w[2] for w in leaves]
    # A repeated first child can start groups of different sizes (a single
    # measurement and three variants of another). Independently require a
    # centred parent above each group and a complete aligned numeric body.
    starts = [i for i, name in enumerate(names) if name == names[0]]
    if not 2 <= len(starts) < count:
        return None
    boundary = leaves[0][0] - 0.5 * pitch
    labels = [w[2] for row in headers for w in row if w[0] < boundary]
    parents = [w for w in headers[0] if w[0] >= boundary]
    if len(labels) != 1 or len(parents) != len(starts):
        return None
    if sum(map(len, headers)) != len(labels) + len(parents) + count:
        return None
    cols = [labels[0]]
    for (x, _, title), start, stop in zip(parents, starts, [*starts[1:], count]):
        group = leaves[start:stop]
        if _VALUE.fullmatch(title) or len(set(names[start:stop])) != len(group):
            return None
        if abs(x - (group[0][0] + group[-1][0]) / 2) > 0.25 * pitch:
            return None
        cols.extend(f"{title} / {name}" for _, _, name in group)
    if len(set(cols)) != count + 1:
        return None
    data = []
    for row in body:
        label, values = row[:-count], row[-count:]
        if not label or label[-1][0] >= boundary:
            return None
        if any(abs(x - leaf[0]) > 0.3 * pitch or not _VALUE.fullmatch(s)
               for (x, _, s), leaf in zip(values, leaves)):
            return None
        data.append((" ".join(w[2] for w in label), *(w[2] for w in values)))
    return HeaderGrid(tuple(cols), tuple(data), (left, top, right, bottom),
                      (body[0][0][1] + body[1][0][1]) / 2, 2)


def horizontal_header_grids(page: Any) -> list[HeaderGrid]:
    if getattr(page, "rotation", 0):
        return []
    try:
        boxes = list(_three_rules(page))
        if not boxes or len(boxes) > 10:
            return []
        words = [((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, str(w[4])) for w in get_pdf_text(page, "words")]
        return [grid for box in boxes if (grid := _match(words, box)) is not None]
    except (RuntimeError, TypeError, ValueError, AttributeError, IndexError, KeyError):
        return []
