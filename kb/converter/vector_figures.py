"""Last-resort recovery of physically isolated diagrams and vector-only plots."""
from __future__ import annotations

from collections import Counter
import re

from .clipped_figures import Panel, _lines

try:
    import fitz
except ImportError:
    fitz = None


def separate_tables(page, page_dict, tables, panels):
    """A table made solely by splitting plot labels has no independent cells."""
    if not panels or not tables:
        return tables, panels
    kept = []
    for table, markdown in tables:
        overlap = [p for p in panels if p.clip.intersects(table)]
        if not overlap:
            kept.append((table, markdown))
            continue
        if len(overlap) != 1 or not overlap[0].caption or not isinstance(markdown, str):
            return tables, []
        panel, = overlap
        labels = list(_lines(page, page_dict))
        if _axis_grid(panel, table, markdown, labels):
            continue
        if any(re.match(r"(?i)^table\s+\w", s) for _, s in labels):
            return tables, []
        # Ignore Markdown separators only. Every data row, including
        # punctuation, must concatenate to a complete printed axis/title.
        words = {re.sub(r"\s+", "", s) for b, s in labels if panel.clip.contains(b)}
        lines = [line for line in markdown.splitlines() if line.strip() and not re.fullmatch(r"[\s:|\-]+", line)]
        values = {re.sub(r"[\s|]+", "", line) for line in lines}
        if (len(values) < 2 or not values <= words or any(len(s) < 6 for s in values)
                or (any(re.search(r"\d", s) for s in values)
                    and not _split_legend_words(lines, labels, table, panel))
                or any(not line.strip().startswith("|") for line in lines)):
            return tables, []
    return kept, panels


def _axis_grid(panel, table, markdown, labels):
    """A pseudo-cell may consist of axis titles, ticks and the clipped legend."""
    if (not panel.clip.contains(table) or table.width < .7 * panel.clip.width
            or table.height < .7 * panel.clip.height or markdown.count("·") < 6):
        return False
    local = [(b, s) for b, s in labels if panel.clip.contains(b)]
    if (any(re.match(r"(?i)^table\s+\w", s) for _, s in local)
            or not any(b.height >= 3 * b.width and len(s) >= 5 for b, s in local)):
        return False
    cells = [v.strip() for v in markdown.split("|") if v.strip() and not re.fullmatch(r"[:\s-]+", v)]
    printed = Counter(word for _, label in local for word in label.split())
    merged = cells[0].replace("·", " ").split() if cells else []
    if len(merged) < 10 or Counter(merged) - printed:
        return False
    if any(word not in printed for cell in cells for word in cell.replace("·", " ").split()):
        return False
    # The first pseudo-cell itself must contain a complete sequence of
    # at least four horizontally aligned, evenly spaced tick values.
    ticks = [b for b, s in local if s in merged and re.fullmatch(r"[-+−]?\d+(?:\.\d+)?", s)]
    for r in ticks:
        x = sorted((b.x0 + b.x1) / 2 for b in ticks if abs(b.y0 - r.y0) < 1)
        if len(x) >= 4 and x[-1] - x[0] > .6 * table.width:
            steps = [j-i for i, j in zip(x, x[1:])]
            if max(steps) - min(steps) < 1:
                return True
    return False


def _split_legend_words(lines, labels, table, panel):
    """An inferred divider cuts the same word in two or more printed labels."""
    if not panel.clip.contains(table) or len(lines) > 8:
        return False
    endings = set()
    for line in lines:
        cells = [s.strip() for s in line.strip().strip("|").split("|")]
        if len(cells) != 2 or not re.fullmatch(r"[A-Za-z]{2,5}[.)\]]?", cells[1]):
            return False
        label = cells[0] + cells[1]
        if not re.search(r"[A-Za-z]{3,}$", cells[0]) or len(label.split()) < 3:
            return False
        matches = [rect for rect, text in labels if text == label and table.contains(rect)]
        if len(matches) != 1:
            return False
        endings.add(label.split()[-1])
    return len(endings) == 1


def _isolated(page, clip):
    """Require real ink inside a clear perimeter, including non-text strokes."""
    if not page.rect.contains(clip) or min(clip.width, clip.height) < 36 or clip.width * clip.height > 400_000:
        return False
    pix = page.get_pixmap(clip=clip, dpi=144, colorspace=fitz.csGRAY, alpha=False)
    w = pix.width
    ink = pix.samples
    if pix.stride != w or not ink:
        return False
    edge = ink[:2*w] + ink[-2*w:] + ink[::w] + ink[1::w] + ink[w-1::w] + ink[w-2::w]
    return min(edge) >= 245 and sum(x < 192 for x in ink) >= .003 * len(ink)


def _diagram(page, labels, paths, caption):
    """A top-of-page network needs nodes, connectors, arrows and short labels."""
    cap = fitz.Rect(caption["bbox"])
    if not .14 * page.rect.height < cap.y0 < .45 * page.rect.height:
        return []
    marks = [p for p in paths if p.get("type") in ("s", "fs", "f")
             and .07 * page.rect.height < p["rect"].y0 < cap.y0]
    if not 10 <= len(marks) <= 300 or any(p["rect"].y1 >= cap.y0 for p in marks):
        return []
    nodes = [p["rect"] for p in marks if p["type"] == "fs" and len(p["items"]) == 4
             and all(op[0] == "c" for op in p["items"]) and min(p["rect"].width, p["rect"].height) > 5]
    arrows = [p["rect"] for p in marks if p["type"] == "fs" and len(p["items"]) == 3
              and all(op[0] == "l" for op in p["items"]) and max(p["rect"].width, p["rect"].height) <= 10]
    links = [p["rect"] for p in marks if p["type"] == "s" and len(p["items"]) == 1
             and p["items"][0][0] == "l" and max(p["rect"].width, p["rect"].height) > 10]
    if min(len(nodes), len(links), len(arrows)) < 3:
        return []
    if sum(any((arrow + (-3, -3, 3, 3)).contains(fitz.Point(x, y))
               for line in links for x, y in ((line.x0, line.y0), (line.x1, line.y1))) for arrow in arrows) < 3:
        return []
    boxes = [p["rect"] for p in marks]
    local = [(r, s) for r, s in labels if .07 * page.rect.height < r.y0 < cap.y0 - 1]
    if len(local) < 6 or any(len(s) > 32 or r.width > .32 * page.rect.width for r, s in local):
        return []
    boxes.extend(r for r, _ in local)
    region = fitz.Rect(min(r.x0 for r in boxes), min(r.y0 for r in boxes),
                       max(r.x1 for r in boxes), max(r.y1 for r in boxes))
    clip = region + (-4, -4, 4, 4)
    if (abs(region.x0 + region.x1 - cap.x0 - cap.x1) > 16 or region.width < .48 * page.rect.width
            or not 4 < cap.y0 - region.y1 <= 24 or not _isolated(page, clip)):
        return []
    return [Panel(region, clip, caption=caption)]


def _rectangles(paths):
    clips = Counter()
    for p in paths:
        if p["type"] != "clip" or len(p["items"]) != 1:
            continue
        r = p["scissor"]
        kind, shape, *_ = p["items"][0]
        if kind == "qu":
            if ({(x, y) for x, y in shape} != {(x, y) for x in (r.x0, r.x1) for y in (r.y0, r.y1)}):
                continue
        elif kind != "re":
            continue
        if min(r.width, r.height) >= 32:
            clips[tuple(r)] += 1
        if len(clips) > 96:
            return []
    return [(fitz.Rect(box), n) for box, n in clips.items()]


def _strip(page, labels, boxes, caption):
    cap = fitz.Rect(caption["bbox"])
    near = [b for b, _ in boxes if 3 <= cap.y0 - b.y1 <= 26 and cap.x0 - 3 <= b.x0 and b.x1 <= cap.x1 + 3]
    row = sorted((q for q in near if not any(o != q and o.contains(q) for o in near)), key=lambda q: q.x0)
    if (not 1 <= len(row) <= 8 or max(abs(row[0].x0 - cap.x0), abs(row[-1].x1 - cap.x1)) > 10
            or any(abs(b.y0 - a.y0) > 3 or abs(b.y1 - a.y1) > 3 or not 0 <= b.x0 - a.x1 < .15 * cap.width
                   for a, b in zip(row, row[1:]))):
        return None
    area = row[0] | row[-1]
    local = [(b, s) for b, s in labels if area.x0 - 4 <= (b.x0 + b.x1) / 2 <= area.x1 + 4
             and area.y0 - 14 <= b.y0 < cap.y0 - 2]
    if len(row) == 1:
        # A strip without text must have distinct repeated child clips.
        inside = sorted((b for b, count in boxes if count >= 2 and b != area and area.contains(b)), key=lambda b: b.x0)
        if (local or not 3 <= len(inside) <= 12 or inside[0].x0 - area.x0 > 12 or area.x1 - inside[-1].x1 > 12
                or any(a.x1 > b.x0 or max(abs(a[i] - b[i]) for i in (1, 3)) > 2 for a, b in zip(inside, inside[1:]))):
            return None
    elif len(row) == 2:
        if not re.search(r"\bleft\b.*\bright\b", caption["caption"], re.I):
            return None
        for frame in row:
            centered = [s for b, s in local if b.y1 <= frame.y0 and abs((b.x0 + b.x1) - (frame.x0 + frame.x1)) < 18]
            if len(centered) != 1 or not any(frame.contains(b) and n > 1 for b, n in boxes):
                return None
    else:
        letters = [m[1] for b, s in sorted(local, key=lambda pair: pair[0].x0)
                   if b.y0 >= area.y1 and (m := re.match(r"^\(([a-z])\)\s", s))]
        if len(letters) < 2 or letters != list("abcdefgh"[:len(letters)]):
            return None
    if any(len(s) > 32 or b.x0 < cap.x0 - 5 or b.x1 > cap.x1 + 5 for b, s in local):
        return None
    for b, _ in local:
        area |= b
    clip = area + (-3, -3, 3, 3)
    if (cap.y0 - clip.y1 < 1 or not _isolated(page, clip)
            or any(clip.intersects(b) and not clip.contains(b) for b, _ in labels)):
        return None
    return Panel(area, clip, caption=caption)


def _marginals(boxes, cap):
    """A joint plot with abutting marginal distributions above and at right."""
    repeated = [q for q, n in boxes if n >= 2 and cap.x0 <= q.x0 and q.x1 <= cap.x1 and 8 < cap.y0 - q.y1 < 64]
    matches = []
    for center in repeated:
        if not .8 < center.height / center.width < 1.2:
            continue
        top = [q for q, n in boxes if n >= 2 and abs(center.y0 - q.y1) < 1
               and max(abs(q[i] - center[i]) for i in (0, 2)) < 1 and .15 < q.height / center.height < .5]
        right = [q for q in repeated if abs(center.x1 - q.x0) < 1
                 and max(abs(q[i] - center[i]) for i in (1, 3)) < 1 and .15 < q.width / center.width < .5]
        if len(top) == len(right) == 1:
            matches.append(top[0] | right[0])
    return matches[0] if len(matches) == 1 else None


def _outlined(page, labels, boxes, caption):
    """Outlined tick labels have no text rectangles. Check the actual ink."""
    cap = fitz.Rect(caption["bbox"])
    plot = _marginals(boxes, cap)
    if not plot:
        return []
    if plot.width >= .8 * cap.width:
        areas = [fitz.Rect(cap.x0, plot.y0 - 3, cap.x1, cap.y0 - 4)]
    else:
        if not re.search(r"\bleft\b.*\bright\b", caption["caption"], re.I):
            return []
        spans = [q for q, _ in boxes if 5 < cap.y0 - q.y1 < 18 and q.height >= plot.height
                 and cap.x0 <= q.x0 and q.x1 <= cap.x1 and .3 < q.width / cap.width < .5]
        areas = sorted(spans, key=lambda q: q.x0)
        if (len(areas) != 2 or not 1 <= areas[1].x0 - areas[0].x1 < 12 or not areas[1].contains(plot)
                or abs(areas[0].y1 - areas[1].y1) > 1):
            return []
    results = []
    for area in areas:
        clip = area + (-1, -2, 1, 2)
        if any(clip.intersects(r) for r, _ in labels) or not _isolated(page, clip):
            return []
        results.append(Panel(area, clip, caption=caption))
    return results


def _side_caption_plot(page, paths, frame, labels, caption):
    """A narrow note alongside a single plot can hide both axis titles."""
    cap = fitz.Rect(caption["bbox"])
    if not (abs(frame.y0 - cap.y0) <= 4 and 6 <= cap.x0 - frame.x1 <= 24
            and frame.width >= .25 * page.rect.width and .6 <= cap.height / frame.height <= 1.5
            and cap.width < .8 * frame.width and len(caption["caption"]) > 80):
        return []
    if not any(p["type"] == "clip" and max(abs(a - b) for a, b in zip(p["scissor"], frame)) < 1
               for p in paths):
        return []
    side = frame + (-50, -4, 3, 35)
    local = [(r, t) for r, t in labels if side.intersects(r)]
    if (not all(side.contains(r) and len(t) < 32 for r, t in local)
            or not any(r.x1 < frame.x0 and r.height > 4 * r.width and len(t) > 4 for r, t in local)
            or not any(r.y0 > frame.y1 and r.width > 3 * r.height and len(t) > 4 for r, t in local)):
        return []
    ticks = [r for r, t in local if re.fullmatch(r"[+−-]?\d+(?:\.\d+)?", t)]
    if sum(r.x1 < frame.x0 for r in ticks) < 2 or sum(r.y0 > frame.y1 for r in ticks) < 3:
        return []
    clip = fitz.Rect(frame)
    for r, _ in local:
        clip |= r
    clip += (-4, -4, 4, 4)
    if clip.intersects(cap) or not _isolated(page, clip):
        return []
    return [Panel(frame, clip, caption=caption)]


def vector_panels(page, data, paths, detected, captions):
    if len(detected) > 3 or len(captions) > 2 or len({c["fig_no"] for c in captions}) != len(captions):
        return []
    if not all(re.match(r"(?i)^fig(?:ure)?\.?\s*\d+\s*[.:|]\s*\S.{12,}", c["caption"]) for c in captions):
        return []
    labels = list(_lines(page, data))
    if not detected and len(captions) == 1 and (diagram := _diagram(page, labels, paths, captions[0])):
        return diagram
    if len(detected) == len(captions) == 1:
        if side := _side_caption_plot(page, paths, detected[0], labels, captions[0]):
            return side
    boxes = _rectangles(paths)
    if len(boxes) < 3:
        return []
    panels = []
    for caption in captions:
        if strip := _strip(page, labels, boxes, caption):
            panels.append(strip)
        elif detected and (plots := _outlined(page, labels, boxes, caption)):
            panels.extend(plots)
        else:
            return []
    if any(a.clip.intersects(b.clip) for i, a in enumerate(panels) for b in panels[:i]):
        return []
    placed = []
    for old in detected:
        active = old & page.rect
        owners = [p for p in panels if p.frame.intersects(active)]
        if len(owners) != 1 or owners[0] in placed:
            return []
        full = owners[0].frame
        overlap = full & active
        if overlap.width * overlap.height < .65 * active.width * active.height:
            return []
        placed.append(owners[0])
    return placed + [p for p in panels if p not in placed]
