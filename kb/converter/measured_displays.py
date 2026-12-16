"""Keep a measured quantity, its measurement conditions and its printed number together."""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from .pdf_delimiters import _key, _named_glyphs
from .printed_caption_flow import _line


_PERCENT = re.compile(r"\((?:100|[1-9]\d?(?:\.\d{1,2})?)\s*%\s*,")
_NUMBERED = re.compile(r"\(([1-9]\d{0,3})([a-z]?)\)$")
_LABEL = re.compile(r"\([^()$]+(?:\(\d{4}\))?\)[.,;]?$")
_MAG = r"\d{1,9}(?:\.\d{1,12})?"
_NUMBER = rf"[−+-]?{_MAG}"
_STACK = (rf"\${_NUMBER}(?:\^\{{\+{_MAG}\}}_\{{-{_MAG}\}}"
          rf"|\^\{{\+\({_MAG}\){_MAG}\}}_\{{-\({_MAG}\){_MAG}\}})\$")
_VALUE = re.compile(rf"(?:[<>≤≥]\s*{_NUMBER}|=\s*\(?(?:{_NUMBER}\s*±\s*{_MAG}|{_STACK})\)?)")
_TEX = r"[a-zA-Zα-ωΑ-Ω\\0-9_{}^.,+-]{1,60}"
_LEFT = re.compile(rf"(?:(?:\d{{1,4}} ?)?(?:\${_TEX}\$|[a-zA-Zα-ωΑ-Ω])|\(1 [−-] [a-zA-Z]\))"
                   rf"(?: [a-zA-Z] \$\({_TEX}\)\^\{{[+-]?{_MAG}\}}\$)?")
_BASE = r"[kMGmµn]?(?:eV|m|s|g|yr|Hz|K|pc)"
_UNIT = re.compile(rf"(?:{_BASE}|\${_BASE}\^\{{[+-]?\d{{1,2}}\}}\$)")
_SCALE = re.compile(r"× \$10\^\{[+-]?\d{1,3}\}\$")


def _quantity(text: str) -> bool:
    body = text.removeprefix(r"$\sum$ ").removesuffix(",")
    op = _VALUE.search(body)
    if (not op or not _LEFT.fullmatch(body[:op.start()].strip())
            or op[0].count("(") != op[0].count(")")):
        return False
    tail = body[op.end():].strip()
    return bool(_SCALE.fullmatch(tail) or (len(tail.split()) <= 3 and all(_UNIT.fullmatch(t) for t in tail.split())))


_ARGUMENT = r"\(\d{1,4}, *\d{1,4}\)"
_CONDITION = re.compile(rf" \(([^()$]+(?:{_ARGUMENT}[^()$]*)?)\)[.,;]?$")


def _model_result(text: str) -> bool:
    """A named model or prior may take the place of a confidence percentage."""
    # Collapse balanced math only inside the condition. An offset into
    # the original expression is needed for the strict quantity grammar.
    for m in re.finditer(r" \(", text):
        suffix = text[m.start():]
        label = _CONDITION.fullmatch(re.sub(r"\$[^$\n]{1,24}\$", "X", suffix))
        if not label or not 4 <= len(label[1]) <= 120:
            continue
        settings = re.split(r"[,;]\s*", re.sub(_ARGUMENT, "", label[1]))
        varying = "$" in suffix and label[1].endswith(" varying")
        if (not varying and len(settings) < 2) or not all(
            re.search(r"[a-zA-Zα-ωΑ-Ω]", token) and re.fullmatch(r"[\w .+-]+", token) for token in settings
        ):
            continue
        value = re.sub(rf"^([a-zA-Zα-ωΑ-Ω]){_ARGUMENT}(?= )", r"\1", text[:m.start()])
        if _quantity(value):
            return True
    return False


def estimate_tag(text: str) -> str:
    """Return only the final display number, never a year in the condition."""
    if (not 14 <= len(text) <= 320 or text.count("%") > 1 or "\n" in text
            or not (tag := _NUMBERED.search(text)) or text[tag.start()-1] != " "):
        return ""
    if "%" not in text:
        return tag[1] + tag[2] if _model_result(text[:tag.start()-1]) else ""
    if start := _PERCENT.search(text):
        label = text[start.start():tag.start()-1]
        if (text[start.start()-1] == " " and _LABEL.fullmatch(re.sub(r"\$[^$\n]{1,24}\$", "A", label))
                and _quantity(text[:start.start()-1])):
            return tag[1] + tag[2]
    return ""


@dataclass(frozen=True)
class Estimate:
    start: int
    stop: int
    text: str


class PrintedEstimates:
    """Prove a quantity and its label belong to one horizontal display."""

    def __init__(self, page, *, outlines=False):
        self.page = page
        self.sums = None
        self.extents = {} if outlines else None

    def operator_box(self, span):
        if self.extents and (extent := self.extents.get(_key(span["font"], span["origin"]))):
            left, _, right, _ = span["bbox"]
            y = span["origin"][1]
            return left, y + span["size"] * extent[0], right, y + span["size"] * extent[1]
        return None

    def _sum(self, span, left, size, y):
        if (not re.fullmatch(r"CMEX\d{1,2}|txexs?", span["font"])
                or not .7 < (y - span["origin"][1]) / size < 1.35
                or not -.05 < (left - span["bbox"][2]) / size < .45):
            return False
        if self.sums is None:
            # CID fallback letters are not operators without the embedded glyph.
            self.sums = {(c, point) for c, point, name in _named_glyphs(self.page, {"X", "P"}, outlines=self.extents)
                         if name == "summationdisplay"}
        return (span["text"], _key(span["font"], span["origin"])) in self.sums

    def _render(self, parts, strings):
        if not 1 <= len(parts) <= 7:
            return ""
        stop = len(parts) - int(bool(_NUMBERED.fullmatch(strings[-1])))
        index = next((i for i, s in enumerate(strings) if "%" in s), None)
        if index is not None:
            tail = index if _PERCENT.match(strings[index]) else index + 1
            if tail != index and tail != stop:
                return ""
        elif stop and stop < len(parts):
            tail = stop - int(strings[stop - 1].startswith("("))
        else:
            return ""
        if not 1 <= tail <= 4 or not 0 <= stop - tail <= 2:
            return ""

        has_sum = tail > 1 and len(parts[0]) == 1 and strings[0] in {"X", "P"}
        left = [s for row in parts[int(has_sum):tail] for s in row]
        base = max(left, key=lambda s: s["size"])
        size, y = base["size"], base["origin"][1]
        if not 5 <= size <= 18:
            return ""
        value = _line(left, size, y, measurement=True)
        if not value:
            return ""
        value = re.sub(r"^(\d{1,4})(?=\$)", r"\1 ", value)
        value = re.sub(r"(?<=[a-zA-Z])(?=\$\()", " ", value)
        if has_sum:
            if not self._sum(parts[0][0], left[0]["bbox"][0], size, y):
                return ""
            value = r"$\sum$ " + value

        if stop < len(parts):
            mark = parts[-1]
            if (any(abs(s["origin"][1] - y) > .12 * size or abs(s["size"] - size) > .12 * size for s in mark)
                    or mark[0]["bbox"][0] < max(s["bbox"][2] for row in parts[:stop] for s in row)):
                return ""

        if tail != stop:
            x = parts[tail][0]["bbox"][0]
            if not .3 <= (x - max(s["bbox"][2] for s in left)) / size <= 2.5:
                return ""
            labels, centers = [], []
            for row in parts[tail:stop]:
                baseline = max(row, key=lambda s: s["size"])["origin"][1]
                if abs(row[0]["bbox"][0] - x) > .15 * size or not (label := _line(row, size, baseline)):
                    return ""
                labels.append(label)
                centers.append(baseline)
            if abs(sum(centers) / len(centers) - y) > size * .14:
                return ""
            if len(centers) > 1 and (not .8 < (centers[1] - centers[0]) / size < 1.6 or not labels[1].startswith("+")):
                return ""
            value += " " + "".join(labels)
        if stop < len(parts):
            value += " " + strings[-1]
        return unicodedata.normalize("NFC", value)

    def _rows(self, lines):
        if any(not line["spans"] or tuple(line["dir"]) != (1, 0) for line in lines):
            return []
        parts = [[dict(s, text=s["text"] if "text" in s else "".join(c["c"] for c in s["chars"]))
                  for s in line["spans"]] for line in lines]
        strings = ["".join(s["text"] for s in spans).strip() for spans in parts]
        if not _NUMBERED.search(strings[-1]) or any(not t or re.search(r"[\x00-\x1f$\\#{}_^|\ufffd]", t) for t in strings):
            return []

        results, start, prev = [], 0, None
        for stop, s in enumerate(strings, 1):
            if not (tag := _NUMBERED.search(s)):
                continue
            text = self._render(parts[start:stop], strings[start:stop])
            if estimate_tag(text) != tag[1] + tag[2]:
                return []
            end = parts[stop-1][-1]
            if prev:
                number, suffix, last = prev
                if (not suffix or not tag[2] or tag[1] != number or ord(tag[2]) != ord(suffix) + 1
                        or abs(last["bbox"][2] - end["bbox"][2]) > .5 * end["size"]
                        or not .95 < (end["origin"][1] - last["origin"][1]) / end["size"] < 3):
                    return []
            results.append(Estimate(start, stop, text))
            start, prev = stop, (tag[1], tag[2], end)
        return results

    def _pair(self, first, second):
        left = first.get("lines", ())
        right = second.get("lines", ())
        if not 1 <= len(left) <= 4 or not 1 <= len(right) <= 3:
            return False
        span = right[0]["spans"][0]
        label = span["text"] if "text" in span else "".join(c["c"] for c in span["chars"])
        if not _PERCENT.match(label):
            return False
        a, b = first["bbox"], second["bbox"]
        width = self.page.rect.width
        if (not .55 <= (b[0] - a[2]) / span["size"] <= 1.35
                or not b[2] - a[0] < width * .55 or a[0] < width / 2 < b[2] - .01 * width
                or not b[1] < (a[1] + a[3]) / 2 < b[3]):
            return False
        return len(self.rows(left + right)) == 1

    def blocks(self, blocks, exclude=None):
        """Rejoin only consecutive non-overlapping value and condition blocks in one column."""
        merged = []
        for b in blocks:
            try:
                if merged and self._pair(merged[-1], b):
                    a = merged[-1]
                    lines = a["lines"] + b["lines"]
                    if not exclude or not any(exclude(line) for line in lines):
                        x, y, _, bot = a["bbox"]
                        _, top, right, end = b["bbox"]
                        merged[-1] = {**a, "lines": lines, "bbox": (x, min(y, top), right, max(bot, end))}
                        continue
            except (AttributeError, IndexError, KeyError, TypeError, ValueError, ArithmeticError):
                pass
            merged.append(b)
        return merged

    def rows(self, lines) -> list[Estimate]:
        if not 1 <= len(lines) <= 16 or getattr(self.page, "rotation", 0):
            return []
        try:
            end = lines[-1]["spans"][-1]
            last = end["text"] if "text" in end else "".join(c["c"] for c in end["chars"])
            if last.rstrip().endswith(")"):
                return self._rows(lines)
        except (AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError, ArithmeticError):
            pass
        return []
