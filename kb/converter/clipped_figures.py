"""Validate a PDF's physical clipping regions before grouping fragment detections."""
from __future__ import annotations

from dataclasses import dataclass
import re

from kb.pdf_page_access import get_pdf_text

try:
    import fitz
except ImportError:
    fitz = None


@dataclass(frozen=True)
class Panel:
    frame: fitz.Rect
    clip: fitz.Rect
    label: str = ""
    asset_number: int | None = None


def clear_seam(page, x: float, canvas) -> bool:
    strip = fitz.Rect(x - 1.5, canvas.y0 - 2, x + 1.5, canvas.y1 + 2)
    pix = page.get_pixmap(clip=strip, dpi=144, colorspace=fitz.csGRAY, alpha=False)
    return bool(pix.width >= 6 and pix.height and min(pix.samples) >= 250)


def _lines(page, data):
    for block in (data or get_pdf_text(page, "dict", flags=0))["blocks"]:
        for line in block.get("lines", []):
            text = "".join(str(s.get("text") or "") for s in line["spans"]).strip()
            if text:
                yield fitz.Rect(line["bbox"]), text


def _below(frame, cap, gap=24):
    return 3 <= cap.y0 - frame.y1 <= gap and abs(cap.x0 - frame.x0) <= 4 and abs(cap.x1 - frame.x1) <= 4


def _compound(page, data, drawings, frames, regions, caption):
    """Small raster labels and long strokes inside a single clipped drawing."""
    if (len(frames) != 1 or len(regions) < 6 or not _below(frames[0], caption)
            or not all((frames[0] + (-1, -1, 1, 1)).contains(r) for r in regions)):
        return []
    canvas = frames[0]
    clip = canvas + (-2, -2, 2, 2)
    if not page.rect.contains(clip) or any(r.width > .25 * canvas.width or r.height > .4 * canvas.height for r in regions):
        return []
    icons = [fitz.Rect(v["bbox"]) for v in page.get_image_info()]
    if not all(any(clip.contains(icon) and icon.intersects(r) for icon in icons) for r in regions):
        return []
    lines = [d["rect"] for d in drawings if d["type"] == "s" and d["rect"].width > .6 * canvas.width]
    if not any(clip.contains(fitz.Point(line.x0, line.y0)) and clip.contains(fitz.Point(line.x1, line.y1)) for line in lines):
        return []
    if any(not clip.contains(r) or len(s) > 32 for r, s in _lines(page, data) if clip.intersects(r)):
        return []
    # Keep the previous file of the fragment closest to the caption.
    number = 1 + max(range(len(regions)), key=lambda i: regions[i].y1)
    return [Panel(canvas, clip, asset_number=number)]


def _columns(page, data, canvas, children, regions, cap, text):
    """Respect page clipping, including plots drawn outside the visible canvas."""
    if (len(regions) != 2 or not _below(canvas, cap) or not page.rect.contains(canvas + (-2, -2, 2, 2))
            or not re.search(r"\bleft panel\b.*\bright panel\b", text, re.I)):
        return []
    # Nested clipping paths repeat for different strokes. Keep the four
    # outermost visible plot regions, ignoring zero-area and off-page ones.
    boxes = [fitz.Rect(x) for x in {tuple(b) for b in children if canvas != b and canvas.contains(b)}]
    if len(boxes) > 48:
        return []
    frames = [b for b in boxes if not any(o != b and o.contains(b) for o in boxes)]
    if len(frames) != 4 or any(canvas.intersects(r) for r, _ in _lines(page, data)):
        return []
    a, b, c, d = sorted(frames, key=lambda f: (f.x0, f.y0))
    left, right = a | b, c | d
    if (left.x1 + 8 > right.x0 or abs(left.y0 - right.y0) > canvas.height * .08
            or abs(left.y1 - right.y1) > canvas.height * .08):
        return []
    for pair in ((a, b), (c, d)):
        top, bottom = sorted(pair, key=lambda r: r.y0)
        if (top.y1 >= bottom.y0 or min(top.height, bottom.height) < .35 * canvas.height
                or max(abs(top.x0 - bottom.x0), abs(top.x1 - bottom.x1)) > 3):
            return []
    x = (left.x1 + right.x0) / 2
    if not clear_seam(page, x, canvas):
        return []
    clips = [fitz.Rect(canvas.x0 - 2, canvas.y0 - 2, x - 1, canvas.y1 + 2),
             fitz.Rect(x + 1, canvas.y0 - 2, canvas.x1 + 2, canvas.y1 + 2)]
    order = []
    for r in regions:
        index = 0 if r.x1 < x else 1
        if not clips[index].contains(r & canvas) or not r.intersects((left, right)[index]) or index in order:
            return []
        order.append(index)
    return [Panel((left, right)[i], clips[i], ("left", "right")[i]) for i in order]


def _subcaptions(page, data, clips, regions, cap):
    """Split a joined crop only if every plot has its own printed subcaption."""
    if not 3 <= len(regions) <= 6 or len(clips) < 2:
        return []
    images = [fitz.Rect(row["bbox"]) for row in page.get_image_info()]
    plots = [*clips, *images]
    if not len(regions) <= len(plots) <= min(6, len(regions) + 1):
        return []
    labels = []
    for rect, text in _lines(page, data):
        match = re.match(r"^\(([a-f])\)\s+\S.{4,}", text)
        if match and rect.y1 < cap.y0:
            labels.append((match[1], rect))
    labels.sort(key=lambda v: v[0])
    if "".join(x for x, _ in labels) != "abcdef"[:len(plots)] or len(labels) != len(plots):
        return []
    panels = []
    for letter, rect in labels:
        candidates = [p for p in plots if 1 <= rect.y0 - p.y1 <= 12 and abs(p.x0 + p.x1 - rect.x0 - rect.x1) <= 12]
        if len(candidates) != 1:
            return []
        frame, = candidates
        clip = (frame | rect) + (-1.5, -1.5, 1.5, 1.5)
        if not page.rect.contains(clip) or any(clip.intersects(other.clip) for other in panels):
            return []
        if panels:
            prev = panels[-1].clip
            if not ((prev.x1 <= clip.x0 and abs(prev.y1 - clip.y1) < 2) or prev.y1 < clip.y0):
                return []
        panels.append(Panel(frame, clip, letter))
    if (not 2 < cap.y0 - max(p.clip.y1 for p in panels) < 24 or cap.x0 > min(p.frame.x0 for p in panels) + 24
            or cap.x1 < max(p.frame.x1 for p in panels) - 24):
        return []
    # Preserve the original asset index for the region with the greatest
    # coverage. Each assignment must be unique and have a clear margin.
    order = []
    for r in regions:
        coverage = sorted((((p.frame & r).width * (p.frame & r).height / (p.frame.width * p.frame.height), i)
                           for i, p in enumerate(panels)), reverse=True)
        value, i = coverage[0]
        if value < .3 or value - coverage[1][0] < .15 or i in order:
            return []
        order.append(i)
    return [panels[i] for i in order + [i for i in range(len(panels)) if i not in order]]


def clipped_panels(page, detected, captions, data):
    if not (2 <= len(detected) <= 48 and len(captions) == 1 and captions[0].get("fig_no")):
        return []
    cap = fitz.Rect(captions[0]["bbox"])
    drawings = page.get_drawings(extended=True)
    clips = [item for item in drawings if item["type"] == "clip" and len(item["items"]) == 1
             and item["items"][0][0] == "re" and min(item["scissor"].width, item["scissor"].height) >= 40]
    if not clips:
        return []
    level = min(v["level"] for v in clips)
    frames = [v["scissor"] for v in clips if v["level"] == level]
    if len(frames) == 1:
        if len(detected) == 2:
            return _columns(page, data, frames[0], [v["scissor"] for v in clips if v["level"] == level + 1],
                            detected, cap, captions[0]["caption"])
        return _compound(page, data, drawings, frames, detected, cap)
    return _subcaptions(page, data, frames, detected, cap)
