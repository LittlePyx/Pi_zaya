"""Check for a sentence split by an upper-right plot in a two-column PDF."""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from kb.pdf_page_access import get_pdf_text

from .prose_fidelity import continues, cross_page_sentence


_LABEL = re.compile(r"^Fig(?:\.|ure)\s*(\d{1,3})\s*[.:|]\s*", re.I)
_LINK = re.compile(r"!\[Figure (\d{1,3})\]\(\./assets/page_(\d+)_fig_\d+\.png\)")
_TICK = re.compile(r"^[-−+]?\d+(?:\.\d+)?$")


def _line(row):
    return "".join(s.get("text") or "".join(c["c"] for c in s.get("chars", ())) for s in row["spans"]).strip()


def _compact(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


@dataclass(frozen=True)
class ColumnBreak:
    left: int
    right: int
    tail: str
    head: str
    figure: str


def column_break(blocks, width, height):
    """Require two full body columns, an isolated plot and its own caption.

    The left and right text are consecutive in reading order. Only the
    numbered graphic and its tick labels may stand between their blocks.
    A graph near or below the prose cannot supply a break.
    """
    if width <= 0 or height <= 0:
        return None
    try:
        candidates = []
        for i, block in enumerate(blocks[:-3]):
            rows = block.get("lines", ())
            if len(rows) < 3:
                continue
            last = rows[-1]
            x, top, end, bottom = last["bbox"]
            if not (0 < x < .18 * width and .43 * width < end < .51 * width and bottom > .83 * height):
                continue
            tail = _line(last)
            if not re.search(r"[a-z]$", tail) or len(tail.split()) < 4:
                continue
            ticks, upper, lower = [], height, 0
            for j in range(i + 1, min(len(blocks) - 1, i + 100)):
                panel = blocks[j]
                plot = panel.get("lines", ())
                if not plot or not end + 4 < panel["bbox"][0] < panel["bbox"][2] <= width:
                    break
                caption = _LABEL.match(_line(plot[0]))
                if caption:
                    following = blocks[j + 1].get("lines", ())
                    if (len(ticks) < 5 or upper > .23 * height or lower >= panel["bbox"][1] or len(plot) < 3
                            or max(x for x, _ in ticks) - min(x for x, _ in ticks) < .16 * width
                            or max(y for _, y in ticks) - min(y for _, y in ticks) < .08 * height
                            or any(abs(row["bbox"][0] - panel["bbox"][0]) > 2
                                   or tuple(row["dir"]) != (1, 0) for row in plot)
                            or not _line(plot[-1]).endswith(".") or len(following) < 2):
                        break
                    first = following[0]
                    a, y, b, z = first["bbox"]
                    if (not 0 < y - panel["bbox"][3] < .1 * height or abs(a - panel["bbox"][0]) > 2
                            or abs(a - end) > .07 * width or abs((b - a) - (end - x)) > .04 * width
                            or not .8 < (z - y) / (bottom - top) < 1.25
                            or any(tuple(r["dir"]) != (1, 0) for r in (last, first))):
                        break
                    head = _line(first)
                    if continues(tail, head) and len(head.split()) >= 4:
                        candidates.append(ColumnBreak(i, j + 1, tail, head, caption[1]))
                    break
                labels = [_line(r) for r in plot]
                # An intervening prose line, qualification, or another
                # header must not disappear as a purported axis label.
                if any(len(label) > 45 or len(label.split()) > 6 or label.endswith((".", "?", "!", ";"))
                       or re.search(r"\b(?:not|no|never|except|only|without|if|but|unless|table)\b", label, re.I)
                       or (len(label.split()) > 1 and not re.search(r"[A-Z0-9+≈()]", label))
                       for label in labels):
                    break
                ticks.extend(row["bbox"][:2] for row, label in zip(plot, labels) if _TICK.fullmatch(label))
                upper = min(upper, panel["bbox"][1])
                lower = max(lower, panel["bbox"][3])
        if len(candidates) == 1:
            return candidates[0]
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, ZeroDivisionError):
        pass
    return None


def keep_column_sentence(text: str, page, page_number: int) -> str:
    """Move a complete, matched image and caption to the previous sentence boundary."""
    if page is None or "![Figure " not in text or getattr(page, "rotation", 0):
        return text
    parts = text.split("\n\n")
    for i in range(1, len(parts) - 2):
        image = _LINK.fullmatch(parts[i].strip())
        if not image or int(image[2]) != page_number:
            continue
        caption = _LABEL.match(parts[i+1].lstrip("* "))
        if not caption or caption[1] != image[1]:
            continue
        before, after = parts[i-1].rstrip(), parts[i+2].lstrip()
        if not continues(before, after) or before.endswith(("-", ",")) or "\n" in before + after.rstrip():
            continue
        try:
            import fitz

            data = get_pdf_text(page, "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
            gap = column_break(data["blocks"], page.rect.width, page.rect.height)
        except (AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            return text
        if (not gap or gap.figure != image[1] or not _compact(before).endswith(_compact(gap.tail))
                or not _compact(after).startswith(_compact(gap.head))):
            continue
        prefix, sentence, _ = cross_page_sentence(before, after)
        if (not prefix or not prefix.endswith((".", "!", "?")) or not sentence[:1].isupper()
                or not sentence.endswith((".", "!", "?")) or len(sentence) > 800):
            continue
        joined = before[len(prefix):].lstrip() + " " + after
        if not joined.startswith(sentence):
            continue
        parts[i-1:i+3] = [prefix, parts[i], parts[i+1], joined]
        return "\n\n".join(parts)
    return text
