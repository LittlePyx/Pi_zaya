"""Preserve each panel's identity without repeating a printed caption in prose."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import re

from kb.equation_images import printed_equation

from .text_utils import _normalize_text

PAGE_MARKER = re.compile(r"<!--\s*kb_page:\s*(\d+)\s*-->", re.IGNORECASE)
_IMAGE = re.compile(r"!\[([^\]]*)\]\(\./assets/([^/()]+)\)")
_LABEL = re.compile(r"^fig(?:ure)?\.?\s*(\d{1,4})\s*[.:|]\s*(.*)$", re.I)
_CAPTION_START = re.compile(r"^(?:(?:supplementary|extended data)\s+)?fig(?:ure)?\.?\s*S?\d", re.I)
_BOUNDARY = re.compile(r"^(?:#|~~~|```|\||(?:table|algorithm)\s+\w)", re.I)

_Box = tuple[float, float, float, float]


def _box(coords) -> _Box | None:
    if not isinstance(coords, (tuple, list)) or len(coords) != 4:
        return None
    try:
        x0, y0, x1, y1 = map(float, coords)
    except (ValueError, OverflowError, TypeError):
        return None
    if not all(math.isfinite(x) and x >= 0 for x in (x0, y0, x1, y1)) or min(x1 - x0, y1 - y0) <= 0:
        return None
    return x0, y0, x1, y1


def _row(boxes: list[_Box]) -> bool:
    height = min(b[3] - b[1] for b in boxes)
    if any(max(b[i] for b in boxes) - min(b[i] for b in boxes) > height * .3 for i in (1, 3)):
        return False
    row = sorted(boxes)
    return all(0 <= b[0] - a[2] <= 1.5 * min(a[2] - a[0], b[2] - b[0]) for a, b in zip(row, row[1:]))


def _four_panels(boxes: list[_Box], text: str) -> bool:
    if not re.search(r"\(a\).*\(b\).*\(c\).*\(d\)", text, re.I):
        return False
    by_height = sorted(boxes, key=lambda box: box[1])
    upper, lower = sorted(by_height[:2]), sorted(by_height[2:])
    return (_row(upper) and _row(lower)
            and all(0 <= b[1] - a[3] <= a[3] - a[1]
                    and max(abs(a[i] - b[i]) for i in (0, 2)) <= (a[2] - a[0]) * .15 for a, b in zip(upper, lower)))


def _columns_with_legend(boxes: list[_Box], crops: list[_Box]) -> bool:
    """A short outer plot may have a legend beneath it inside its crop."""
    if len(boxes) != 4 or len(crops) != 4:
        return False
    row = sorted(boxes)
    if not _row(row[:3]):
        return False
    height = min(x[3] - x[1] for x in crops)
    width = min(b[2] - b[0] for b in row)
    return (abs(row[-1][1] - row[0][1]) < height * .05
            and row[-1][3] < row[0][3] and row[-1][3] - row[-1][1] > .3 * height
            and max(b[2] - b[0] for b in row) <= 1.1 * width
            and all(0 <= b[0] - a[2] <= .6 * width for a, b in zip(row, row[1:]))
            and all(max(b[i] for b in crops) - min(b[i] for b in crops) <= .15 * height for i in (1, 3))
            and all(x[0] <= b[0] and x[2] >= b[2] and x[1] <= b[1] and x[3] >= b[3] for b, x in zip(boxes, crops)))


def _aligned(boxes: list[_Box], crops: list[_Box], caption: _Box, text: str) -> bool:
    """A row, two stacked plots or a labelled grid above one spanning caption."""
    left, top, right, _ = caption
    margin = (right - left) * .1
    if any(x0 < left - margin or x1 > right + margin or y1 > top or min(x1 - x0, y1 - y0) < 20
           for x0, y0, x1, y1 in boxes):
        return False
    span = max(b[2] for b in boxes) - min(b[0] for b in boxes)
    if span < .45 * (right - left) or top - max(b[3] for b in boxes) > min(150, .7 * span):
        return False
    if _row(boxes) or _columns_with_legend(boxes, crops):
        return True
    if len(boxes) == 4:
        return _four_panels(boxes, text)
    if len(boxes) != 2:
        return False
    height = min(b[3] - b[1] for b in boxes)
    a, b = sorted(boxes, key=lambda box: box[1])
    gap = b[1] - a[3]
    if gap < 0 or gap > 1.5 * max(a[3] - a[1], b[3] - b[1]):
        return False
    if max(abs(a[i] - b[i]) for i in (0, 2)) <= span * .05 and gap <= height * .5:
        return True
    labelled = re.search(r"\btop\b.*\bbottom\b|\(a\).*\(b\)", text, re.I)
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    return bool(labelled and overlap >= .8 * min(a[2] - a[0], b[2] - b[0]))


def _body(text: str, number: int) -> str:
    match = _LABEL.match(_normalize_text(text).replace("**", "").strip())
    if not match or int(match[1]) != number:
        return ""
    value = re.sub(r"(?<=[A-Za-z])-\s+(?!(?:and|or|nor)\b)(?=[a-z])", "", match[2])
    return re.sub(r"\s+", "", value)


def _matches_page(page: str, entries: list[dict], number: int, body: str) -> bool:
    names, captions, boundaries = [], [], []
    positions = []
    for i, raw in enumerate(page.splitlines()):
        text = raw.strip()
        if image := _IMAGE.fullmatch(text):
            if printed_equation(text, entries[0].get("page")):
                boundaries.append(i)
                continue
            if image[1] and not re.fullmatch(rf"fig(?:ure)?\.?(?:\s*{number})?", image[1], re.I):
                return False
            names.append(image[2])
            positions.append(i)
        elif _CAPTION_START.match(text.lstrip("*")):
            value = _body(text, number)
            # A wrapped "as shown in Fig. N, ..." is prose, even if
            # post-processing emphasized the number at the start of its line.
            if value.startswith(","):
                boundaries.append(i)
                continue
            if value != body and not (len(value) >= 48 and body.startswith(value)):
                return False
            captions.append(value)
            positions.append(i)
        elif (_BOUNDARY.match(text.lstrip("*")) or re.search(r"(?:[A-Za-z]{2,}\s+){5}[A-Za-z]{2,}|[\u4e00-\u9fff]{12}", text)):
            boundaries.append(i)
    return (body in captions and Counter(names) == Counter(row["asset_name"] for row in entries)
            and not any(positions[0] < i < positions[-1] for i in boundaries))


def _retained_pair(boxes: list[_Box], crops: list[_Box], caption: _Box, text: str, owner: int) -> bool:
    """Check two surviving crops only. Never reactivate discarded colour scales."""
    if len(boxes) != 2 or len(crops) != 2:
        return False
    plot, peer = boxes[owner], boxes[1 - owner]
    full, detail = crops[owner], crops[1 - owner]
    width, height = plot[2] - plot[0], plot[3] - plot[1]
    w, h = peer[2] - peer[0], peer[3] - peer[1]
    if (not all(c[0] <= b[0] < b[2] <= c[2] and c[1] <= b[1] < b[3] <= c[3] for b, c in zip(boxes, crops))
            or min(width, height, h) < 30 or not plot[2] < peer[0]
            or abs(plot[1] + plot[3] - peer[1] - peer[3]) > .2 * min(height, h)
            or not (caption[0] <= plot[0] and peer[2] <= caption[2])
            or not (0 <= caption[1] - max(plot[3], peer[3]) <= height * .5)):
        return False
    gap = peer[0] - plot[2]
    if w < .1 * h:
        # A vertical scale inside the parent crop, next to a larger plot.
        return (.2 * height <= h <= .8 * height and gap <= .1 * width
                and full[0] <= detail[0] < detail[2] <= full[2]
                and full[1] <= detail[1] < detail[3] <= full[3])
    return bool(re.search(r"\(a\).*\(b\)", text, re.I) and not re.search(r"\(c\)", text, re.I)
                and .5 * width <= w <= width and .5 * height <= h <= height
                and gap <= 1.25 * w and full[2] < detail[0]
                and abs(full[3] - detail[3]) <= .1 * h and full[3] <= caption[1])


def _spanning_legend(entries, boxes, crops, caption) -> bool:
    if len(boxes) != len(crops) or not 4 <= len(boxes) <= 5 or boxes != crops:
        return False
    legends = [i for i, r in enumerate(entries) if r.get("panel_label") == "legend"]
    if len(legends) != 1:
        return False
    legend = boxes[legends[0]]
    columns = sorted(b for b in boxes if b != legend)
    return (len(columns) == len(boxes) - 1 and _row(columns) and 5 < legend[3] - legend[1] < 32
            and abs(legend[0] - columns[0][0]) <= 2 and abs(legend[2] - columns[-1][2]) <= 2
            and legend[3] < caption[1] and all(c[3] - c[1] >= 50 for c in columns)
            and (all(0 <= c[1] - legend[3] <= 2 for c in columns)
                 or all(0 <= legend[1] - c[3] <= 2 for c in columns))
            and all(0 <= c[0] - b[2] <= 1 for b, c in zip(columns, columns[1:]))
            and _aligned(columns, columns, caption, ""))


def _subcaption_grid(entries, boxes, crops, caption) -> bool:
    """Both the printed label sequence and the physical grid must agree."""
    labels = [str(r.get("panel_label") or "") for r in entries]
    if (len(crops) != len(boxes) or not 3 <= len(entries) <= 6
            or sorted(labels) != list("abcdef"[:len(entries)])):
        return False
    previous = None
    for _, b, c in sorted(zip(labels, boxes, crops)):
        if (not (c[0] <= b[0] < b[2] <= c[2] and c[1] <= b[1] < b[3] <= c[3] < caption[1])
                or min(b[2] - b[0], b[3] - b[1]) < 32):
            return False
        if previous and not ((previous[2] <= c[0] and abs(previous[3] - c[3]) <= 2)
                             or 0 < c[1] - previous[3] <= 24):
            return False
        previous = c
    return (0 < caption[1] - max(c[3] for c in crops) <= 24
            and min(c[0] for c in crops) >= caption[0] - 26
            and max(c[2] for c in crops) <= caption[2] + 26)


def _anchor(entries: list[dict], *, retained: bool = False) -> dict | None:
    if not 2 <= len(entries) <= 6:
        return None
    anchors = [r for r in entries if r.get("caption_bbox")]
    if len(anchors) != 1:
        return None
    anchor, = anchors
    number = anchor.get("fig_no")
    if not isinstance(number, int) or number <= 0:
        return None
    if any(r.get("fig_no") not in (None, 0, number) or r.get("fig_ident") not in (None, "", str(number))
           or (not r.get("fig_no") and r.get("caption")) for r in entries):
        return None
    # Expanded crops can already contain the entire multi-panel plot.
    # Two visual boxes alone do not imply two different saved images.
    crops = [_box(row["crop_bbox"]) for row in entries if row.get("crop_bbox") is not None]
    if crops and (len(crops) != len(entries) or None in crops or len(set(crops)) != len(crops)):
        return None
    text = str(anchor.get("caption") or "")
    caption = _box(anchor["caption_bbox"])
    boxes = [box for r in entries if (box := _box(r.get("bbox")))]
    if (caption and len(boxes) == len(entries) and len(_body(text, number)) >= 20
            and (_aligned(boxes, crops, caption, text)
                 or _spanning_legend(entries, boxes, crops, caption)
                 or _subcaption_grid(entries, boxes, crops, caption)
                 or ((retained or (anchor.get("panel_label") == "plot"
                                   and any(r.get("panel_label") == "scale" for r in entries)))
                     and _retained_pair(boxes, crops, caption, text, entries.index(anchor))))):
        return anchor
    return None


def _labelled_pair(entries: list[dict]) -> bool:
    """Two side-by-side panels with one left/right caption below a separate plot."""
    if len(entries) != 3:
        return False
    captions = [(r, _box(r["caption_bbox"])) for r in entries if r.get("caption_bbox")]
    if len(captions) != 2 or not all(box for _, box in captions):
        return False
    (upper, first), (lower, last) = sorted(captions, key=lambda item: item[1][1])
    upper_no = upper.get("fig_no")
    if (not upper_no or upper_no == lower.get("fig_no")
            or not _body(str(upper.get("caption") or ""), upper_no)
            or not re.search(r"\bleft\s*:.*\bright\s*:", str(lower.get("caption") or ""), re.I)):
        return False
    top = _box(upper.get("crop_bbox")) or _box(upper.get("bbox"))
    if not top or top[3] > first[1] or first[3] >= last[1]:
        return False
    pair = [r for r in entries if r is not upper]
    return _anchor(pair) is lower and first[3] < min(float(r["bbox"][1]) for r in pair)


def distinct_panel_links(metadata: dict[str, dict], md: str, page: int) -> bool:
    """A shared caption cannot replace another, already-linked physical panel."""
    entries = list(metadata.values())
    if any(not isinstance(r, dict) or r.get("page") != page for r in entries):
        return False
    if not (_anchor(entries) or _labelled_pair(entries)):
        return False
    names = [m[2] for m in _IMAGE.finditer(md) if not printed_equation(m[0], page)]
    return sorted(names) == sorted(metadata)


def order_printed_panels(metadata: dict[str, dict], md: str, page: int) -> str:
    """Keep stable file names, but display a single contiguous group in printed order."""
    if (not all(isinstance(row, dict) and row.get("panel_label") for row in metadata.values())
            or not distinct_panel_links(metadata, md, page)):
        return md
    anchor = _anchor(list(metadata.values()))
    if not anchor:
        return md
    lines = md.splitlines(keepends=True)
    positions = [i for i, s in enumerate(lines) if _IMAGE.fullmatch(s.strip()) and not printed_equation(s, page)]
    if (len(positions) != len(metadata) or any(lines[i].strip() and i not in positions
                                              for i in range(positions[0], positions[-1]))):
        return md
    # Never reorder an alt text separately from its source image.
    originals = {_IMAGE.fullmatch(lines[i].strip())[2]: lines[i].strip() for i in positions}
    labels = [str(r["panel_label"]) for r in metadata.values()]
    if sorted(labels) not in (list("abcdef"[:len(labels)]), ["left", "right"]):
        return md
    for i, name in zip(positions, sorted(metadata, key=lambda k: metadata[k]["panel_label"])):
        lines[i] = lines[i].replace(lines[i].strip(), originals[name])
    j = next((k for k in range(positions[-1] + 1, len(lines)) if lines[k].strip()), None)
    if j is not None:
        # A short final line below a panel can be lost as noise. Accept
        # only an unfinished verbatim prefix of the same physical caption.
        original = lines[j].strip()
        partial = _body(original.strip("*"), anchor["fig_no"])
        full = _body(anchor["caption"], anchor["fig_no"])
        if (partial.endswith((",", "，")) and full.startswith(partial)
                and len(partial) >= 80 and 0 < len(full) - len(partial) <= 48
                and full[len(partial):] not in re.sub(r"\s+", "", "".join(lines[j+1:j+4]))):
            lines[j] = lines[j].replace(original, "*" + anchor["caption"] + "*")
    return "".join(lines)


def has_plot_caption(metadata: dict[str, dict], md: str, page: int) -> bool:
    """Preserve a complete run of verified plots followed by their printed caption."""
    if not all(isinstance(r, dict) and r.get("panel_label") and r.get("page") == page for r in metadata.values()):
        return False
    anchor = _anchor(list(metadata.values()))
    if not anchor:
        return False
    number = anchor["fig_no"]
    lines = [s.strip() for s in md.splitlines() if s.strip()]
    images = [i for i, line in enumerate(lines) if _IMAGE.fullmatch(line) and not printed_equation(line, page)]
    return bool(len(images) == len(metadata) and images[-1] - images[0] + 1 == len(images)
                and images[-1] + 1 < len(lines) and distinct_panel_links(metadata, md, page)
                and _body(lines[images[-1] + 1].strip("*"), number) == _body(anchor["caption"], number))


def recover_lower_caption(entries: list[dict], candidates: list[dict], assigned: dict[int, dict]) -> None:
    """An oversized second plot can include its own caption inside the bottom edge."""
    if len(entries) != 2 or len(candidates) != 2 or len(assigned) != 1:
        return
    index, = assigned
    prev = assigned[index]
    caption = next((c for c in candidates if c is not prev), None)
    if not caption or not prev.get("fig_no") or not caption.get("fig_no") or caption["fig_no"] == prev["fig_no"]:
        return
    label = str(caption.get("caption") or "")
    if (len(_body(label, caption["fig_no"])) < 16
            or not _body(str(prev.get("caption") or ""), prev["fig_no"])):
        return
    first, last = _box(prev.get("bbox")), _box(caption.get("bbox"))
    upper, lower = _box(entries[index].get("bbox")), _box(entries[1 - index].get("bbox"))
    if not first or not last or not upper or not lower:
        return
    width, height = lower[2] - lower[0], lower[3] - lower[1]
    if (upper[3] <= first[1] and first[3] <= lower[1] and lower[1] - first[3] < height * .25
            and abs(upper[0] - lower[0]) <= width * .05 and abs(upper[2] - lower[2]) <= width * .05
            and lower[1] + height * .7 <= last[1] < last[3] <= lower[3]
            and lower[3] - last[3] <= height * .12 and .5 * width <= last[2] - last[0] <= width * 1.3
            and abs(last[0] + last[2] - lower[0] - lower[2]) <= width * .25):
        assigned[1 - index] = caption


def unresolved_lower_panels(rows: list[dict]) -> set[str]:
    """The upper caption must not attach to a lower panel by proximity."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["page"]].append(row)
    return {r["asset_name"] for entries in groups.values() if _labelled_pair(entries)
            for r in entries if not r.get("caption_bbox")}


def associate_panels(rows: list[dict], md: str, printed: dict[str, str]) -> None:
    """Only use one physical caption, corroborated by its text and the surviving crops."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["page"]].append(row)
    parts = PAGE_MARKER.split(md)
    numbers = [int(key) if len(key) <= 9 else 0 for key in parts[1::2]]
    counts = Counter(numbers)
    for key, page in zip(numbers, parts[2::2]):
        entries = groups.get(key, [])
        if not key or counts[key] != 1 or all(r.get("fig_no") for r in entries):
            continue
        if _labelled_pair(entries):
            # Two independent figures can occupy one page. Require the
            # upper figure and its printed caption to be intact, then check
            # the lower pair as a separate group in the original order.
            upper = min((r for r in entries if r.get("caption_bbox")), key=lambda r: float(r["caption_bbox"][1]))
            images = [m for m in _IMAGE.finditer(page) if not printed_equation(m[0], key)]
            if len(images) != 3 or images[0][2] != upper["asset_name"]:
                continue
            start = images[1].start()
            number = upper["fig_no"]
            body = _body(printed.get(upper["asset_name"], ""), number)
            if not body or not _matches_page(page[:start], [upper], number, body):
                continue
            entries = [r for r in entries if r is not upper]
            page = page[start:]
        anchor = _anchor(entries, retained=True)
        if not anchor:
            continue
        name, number = anchor["asset_name"], anchor["fig_no"]
        body = _body(printed.get(name, ""), number)
        if body != _body(anchor["caption"], number) or not _matches_page(page, entries, number, body):
            continue
        for row in entries:
            if not row.get("fig_no"):
                row.update(fig_no=number, fig_ident=str(number), caption=anchor["caption"], shared_caption_from=name)
