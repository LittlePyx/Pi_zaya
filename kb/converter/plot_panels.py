"""Recover complete, individually labelled plots from a shared PDF drawing."""
from __future__ import annotations

import re

from kb.pdf_page_access import get_pdf_text

from .clipped_figures import Panel, clear_seam, clipped_panels
from .plot_canvases import appendix_label, appendix_panel, verified_canvases
from .framed_graphics import paired_graphics
from .vector_figures import vector_panels

try:
    import fitz
except ImportError:
    fitz = None


def _frames(drawings: list[dict], detected: list[fitz.Rect]):
    # Curve fragments need not reach either axis. Require nested rectangular
    # plot backgrounds and the actual left and bottom axes at their edges.
    boxes = []
    lines = set()
    for drawing in drawings:
        if len(drawing["items"]) != 1:
            continue
        kind = drawing["items"][0][0]
        rect = drawing["rect"]
        if kind == "re" and drawing["type"] == "f" and min(rect.width, rect.height) >= 32:
            if min(drawing.get("fill") or (0,)) >= .99 and drawing.get("fill_opacity") == 1:
                boxes.append(rect)
        if kind == "l" and drawing["type"] == "s":
            lines.add(tuple(round(x, 1) for x in rect))
    canvases = [b for b in boxes if all(b.contains(r) for r in detected)]
    if len(canvases) != 1:
        return None
    canvas, = canvases
    axes = sorted([b for b in boxes if b != canvas and canvas.contains(b)], key=lambda b: b.x0)
    if not len(detected) <= len(axes) <= 3:
        return None
    for b in axes:
        x, y, right, bottom = (round(v, 1) for v in b)
        if ((x, y, x, bottom) not in lines or (x, bottom, right, bottom) not in lines
                or abs(b.y0 - axes[0].y0) > 1 or abs(b.y1 - axes[0].y1) > 1
                or b.height < .5 * canvas.height):
            return None
    if any(a.x1 + 5 > b.x0 for a, b in zip(axes, axes[1:])):
        return None
    return canvas, axes


def _seam(page, canvas, a, b, labels):
    """A unique clear gap between both plots, including ticks, titles and vertical labels."""
    ends = [(r.x0, r.x1) for r, _ in labels if r.x1 > a.x1 and r.x0 < b.x0]
    left = a.x1
    gaps = []
    for x, right in sorted(ends) + [(b.x0, b.x0)]:
        if x > left:
            gaps.append((x - left, (x + left) / 2))
        left = max(right, left)
    gaps.sort(reverse=True)
    if not gaps or gaps[0][0] < 5 or (len(gaps) > 1 and gaps[1][0] > gaps[0][0] * .8):
        return None
    x = gaps[0][1]
    # A line or symbol may be drawn as a vector without any text box.
    return x if clear_seam(page, x, canvas) else None


def _panels(page, detected, captions, data):
    if (len(detected) not in (2, 3) or page.rotation or len(captions) != 1
            or not captions[0].get("fig_no") or any(r.is_empty or r.is_infinite for r in detected)):
        return []
    if not (found := _frames(page.get_drawings(), detected)):
        return []
    canvas, axes = found
    caption = fitz.Rect(captions[0]["bbox"])
    letters = "abc"[:len(axes)]
    if (not 3 <= caption.y0 - canvas.y1 <= 32 or caption.x0 > axes[0].x0 or caption.x1 < axes[-1].x1
            or not page.rect.contains(canvas + (-2, -2, 2, 2))
            or re.findall(r"(?<!\w)\(?([a-z])\)", captions[0]["caption"].lower()) != list(letters)):
        return []
    order = []
    for rect in detected:
        owners = [i for i, frame in enumerate(axes) if frame.contains(rect)]
        if len(owners) != 1 or owners[0] in order:
            return []
        order.append(owners[0])

    labels = []
    outer = canvas + (-2, -2, 2, 2)
    for block in (data or get_pdf_text(page, "dict", flags=0))["blocks"]:
        for line in block.get("lines", []):
            rect = fitz.Rect(line["bbox"])
            if not outer.intersects(rect):
                continue
            text = "".join(str(s.get("text") or "") for s in line["spans"]).strip()
            if not outer.contains(rect) or len(text) > 72 or re.match(r"(?i)^(?:fig(?:ure)?|table)\.?\s*\d", text):
                return []
            if text:
                labels.append((rect, text))
    cuts = [outer.x0]
    for a, b in zip(axes, axes[1:]):
        x = _seam(page, canvas, a, b, labels)
        if x is None:
            return []
        cuts.append(x)
    cuts.append(outer.x1)
    panels = []
    for i, frame in enumerate(axes):
        clip = fitz.Rect(cuts[i] + (1 if i else 0), outer.y0,
                         cuts[i+1] - (1 if i + 1 < len(axes) else 0), outer.y1)
        local = [(r, s) for r, s in labels if clip.contains(r)]
        titles = [m[1] for r, s in local if r.y0 < frame.y0 and (m := re.match(r"^\(?([a-z])\)", s.lower()))]
        if titles != [letters[i]] or not any(r.y0 >= frame.y1 for r, _ in local):
            return []
        panels.append(Panel(frame, clip, letters[i]))
    if not all(sum(p.clip.contains(r) for p in panels) == 1 for r, _ in labels):
        return []
    # Existing asset names retain their physical meaning. Append a missed
    # frame even when it is to the left of the original detections.
    return [panels[i] for i in order + [i for i in range(len(panels)) if i not in order]]


def crop_plan(converter, page, detected, captions, lines, *, page_dict=None):
    """Use the same initial geometry for normal crops and duplicate checks."""
    from .page_figure_metadata import expand_visual_crop_for_intersecting_caption

    width, height = page.rect.width, page.rect.height

    def ordinary(rect):
        full = rect.width * rect.height >= width * height * .4 or rect.width >= width * .55
        raw = converter._expanded_visual_crop_rect(rect=rect, page_w=width, page_h=height,
                                                   is_full_width=full, line_boxes=lines)
        return expand_visual_crop_for_intersecting_caption(
            raw, visual_rect=rect, caption_candidates=list(captions or []), page_w=width, page_h=height,
        )

    panels = verified_plot_panels(page, detected, captions, page_dict=page_dict, ordinary=ordinary)
    return panels, ordinary


def verified_plot_panels(page, detected, captions, *, page_dict=None, ordinary=None) -> list[Panel]:
    """Fail closed on ambiguous or unavailable drawing information."""
    if fitz is None:
        return []
    try:
        captions = captions or []
        numbers = [c.get("fig_no") for c in captions]
        if (page.rotation or max(page.rect.width, page.rect.height) > 2000 or len(captions) > 4
                or not all(numbers) or len(detected) > 48
                or any(r.is_empty or r.is_infinite for r in detected)):
            return []
        if not captions:
            return appendix_panel(page, page_dict, detected)
        if result := _panels(page, detected, captions, page_dict):
            return result
        paths = page.get_drawings(extended=True)
        if not paths:
            return []
        if page_dict is None:
            page_dict = get_pdf_text(page, "dict", flags=0)
        return (clipped_panels(page, detected, captions, page_dict, paths)
                or verified_canvases(page, page_dict, paths, detected, captions, ordinary=ordinary)
                or paired_graphics(page, page_dict, paths, detected, captions)
                or vector_panels(page, page_dict, paths, detected, captions))
    except (AttributeError, KeyError, IndexError, TypeError, RuntimeError, ValueError, OverflowError):
        return []


def panel_captions(panels, candidates):
    if not panels or any(p.caption is None for p in panels):
        return candidates
    return [c for c in candidates if any(c is p.caption for p in panels)]


def match_panel_captions(converter, page, entries, panels, candidates):
    """A side caption can fall outside the vertical-distance matcher's range."""
    captions = panel_captions(panels, candidates)
    results = converter._match_figure_entries_with_captions(
        page=page, figure_entries=entries, caption_candidates=captions,
    )
    if (len(panels) == len(results) == 1 and not results[0].get("fig_no")
            and panels[0].caption and captions == [panels[0].caption]
            and list(panels[0].clip) == results[0].get("crop_bbox")):
        cap = panels[0].caption
        results[0].update(fig_no=cap["fig_no"], fig_ident=cap.get("fig_ident") or str(cap["fig_no"]),
                          caption=cap["caption"], caption_bbox=cap["bbox"])
    return results


def _printed_figures(md):
    from .shared_figure_captions import PAGE_MARKER

    if md is None:
        return {}
    try:
        parts = PAGE_MARKER.split(md.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError):
        return {}
    items = {}
    for number, page in zip(parts[1::2], parts[2::2]):
        if len(number) > 9 or not int(number):
            continue
        figures = {int(v) for v in re.findall(r"(?im)^\s*\*\*Figure\s+(\d{1,4})\.\*\*\s+\S", page)}
        figures.update(re.findall(r"(?m)^\s*\*\*Figure\s+([A-Z]\.\d{1,3})\.\*\*\s+\S", page))
        items[int(number)] = set() if int(number) in items else figures
    return items


def incomplete_layouts(doc, rows: list[dict], *, md=None) -> dict[int, tuple[int, int]]:
    """Find old crops that need reconversion, not merely a higher resolution."""
    from .page_figure_metadata import extract_page_figure_caption_candidates

    if doc is None or fitz is None:
        return {}
    printed = _printed_figures(md)
    pages = {n: [] for n, ids in printed.items() if ids}
    for row in rows:
        if isinstance(row.get("page"), int):
            pages.setdefault(row["page"], []).append(row)
    affected = {}
    for number, group in pages.items():
        if not 1 <= number <= len(doc) or len(group) > 48:
            continue
        if not all(r.get("bbox") and r.get("crop_bbox") for r in group):
            continue
        try:
            page = doc[number - 1]
            data = get_pdf_text(page, "dict", flags=0)
            caps = extract_page_figure_caption_candidates(page, page_dict=data)
            numbers = {c["fig_no"] for c in caps}
            if not numbers and len(group) <= 1 and (label := appendix_label(page, data)):
                numbers.add(label[0])
            if not numbers.intersection(printed.get(number, set()) | {r.get("fig_no") for r in group}):
                continue
            panels = verified_plot_panels(page, [fitz.Rect(r["bbox"]) for r in group], caps, page_dict=data)
            if not panels:
                continue
            if not group and caps and any(p.caption is None or p.caption["fig_no"] not in printed[number] for p in panels):
                continue
            if len(panels) != len(group) or any(
                not (fitz.Rect(r["crop_bbox"]) + (-2, -2, 2, 2)).contains(p.clip) for r, p in zip(group, panels)
            ):
                affected[number] = len(group), len(panels)
        except (AttributeError, KeyError, IndexError, TypeError, RuntimeError, ValueError, OverflowError):
            continue
    return affected
