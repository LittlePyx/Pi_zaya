"""Restrict large off-plot drawing paths before they can mask body text."""
from __future__ import annotations

import re

from kb.pdf_page_access import get_pdf_text

try:
    import fitz
except ImportError:
    fitz = None


def _prose_rows(page):
    try:
        data = get_pdf_text(page, "dict", flags=0)
        for block in data.get("blocks", []):
            for line in block.get("lines", []):
                text = "".join(s["text"] for s in line["spans"])
                if (tuple(line.get("dir", (1, 0))) == (1, 0)
                        and (len(re.findall(r"[a-zA-Z]{2,}", text)) >= 5
                             or len(re.findall(r"[\u3400-\u9fff]", text)) >= 12
                             or re.search(r"[<>=±≤≥]\s*[+-]?\d+\.\d+\s+\([^()]{3,}", text))):
                    yield fitz.Rect(line["bbox"])
    except (AttributeError, TypeError, KeyError, ValueError, RuntimeError):
        return


def visible_paths(page):
    """Track clip lifetimes. Preserve ordinary detections when no prose is at risk."""
    try:
        drawings = page.get_drawings(extended=True)
    except (TypeError, NotImplementedError):
        drawings = page.get_drawings()
    limits = []
    prose = None
    for item in drawings or ():
        level = item.get("level", 0)
        while limits and limits[-1][0] >= level:
            limits.pop()
        if item.get("type") == "clip":
            box = item.get("scissor")
            if box is not None and not box.is_infinite:
                limits.append((level, (limits[-1][1] & box) if limits else box))
            continue
        if item.get("type") == "group":
            continue
        rect = item.get("rect")
        if (limits and rect and item.get("type") in ("s", "fs", "f")
                and rect.width >= .12 * page.rect.width and rect.height >= .05 * page.rect.height):
            visible = rect & limits[-1][1]
            # A clipped curve can extend slightly into the opposite
            # column. The text extractor masks rows at 40% overlap.
            middle = page.rect.width / 2
            across = (not visible.is_empty and rect.x0 < middle < rect.x1
                      and (visible.x1 < middle or middle < visible.x0))
            if (across or rect.height - visible.height > .10 * page.rect.height
                    or rect.width - visible.width > .20 * page.rect.width):
                if prose is None:
                    prose = list(_prose_rows(page))
                if sum(not visible.intersects(r) and rect.intersects(r)
                       and (r & rect).width >= (.40 if across else .50) * r.width for r in prose) >= 2:
                    if not visible.is_empty:
                        yield {**item, "rect": visible}
                    continue
        yield item
