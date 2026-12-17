"""Recover short, physically inline comparisons from fragmented prose rows."""
from __future__ import annotations

from collections import Counter
import re

from kb.pdf_page_access import get_pdf_text

from .pdf_delimiters import _key, _named_glyphs
from .printed_caption_flow import _line, _rows


_EXTENSION = re.compile(r"txexs?|CMEX\d{1,2}")
_WORDS = re.compile(r"\b[A-Za-z]{2,}\b")
_CAPTION = re.compile(r"^(?:Fig(?:ure|\.)|Table)\s*\d", re.I)
_ASIDE = re.compile(r"^\([a-zA-Z]{2,} [^()]{8,200}\)[,;]? [a-zA-Z]{2,}\b")


_SCI_NUMBER = r"[+−-]?\d+(?:\.\d+)?[eE][+−-]?\d{1,3}"
_EXPONENTIAL = re.compile(
    rf"(?<!\S)[A-Za-zα-ωΑ-Ω]\s*=\s*{_SCI_NUMBER}(?:, +{_SCI_NUMBER}){{0,5}}(?=[,;.]? [A-Za-z]|\.$)"
)
_SAMPLE_COUNT = re.compile(r"(?<!\S)[A-Z] *= *[1-9]\d{0,8}(?= [A-Za-z])")


_TIMESTAMP = re.compile(r"(?<!\S)\d{4}-\d{2}-\d{2}[T_]\d{2}:\d{2}(?::\d{2})?Z?(?=\s|[.,;)]|$)")


def _timestamp_prose(text, spans) -> bool:
    """Timestamps in a sentence share the prose baseline, unlike indices and stacked limits."""
    if not _TIMESTAMP.search(text):
        return False
    prose = _TIMESTAMP.sub(" ", text)
    if len(_WORDS.findall(prose)) < 4 or re.search(r"[\x00-\x1f\\_$^{}=|\ufffd]", prose):
        return False
    first = spans[0]
    size = first["size"]
    return 6 <= size <= 18 and all(
        abs(s["size"] - size) <= size * .1 and abs(s["origin"][1] - first["origin"][1]) <= size * .1
        and -size * .25 <= s["bbox"][0] - p["bbox"][2] <= size for p, s in zip(spans, spans[1:])
    )


def _inline_literals(source, spans):
    """Keep timestamps and scientific settings on the original prose baseline."""
    text = "".join(s["text"] for s in spans)
    if ":" in text and "-" in text and _timestamp_prose(text, spans):
        return {**source, "verified_prose": True, "printed_comparison": text.strip()}, 1
    if "=" not in text or not (m := _EXPONENTIAL.search(text)):
        return None
    tail = text[m.end():]
    remainder = _SAMPLE_COUNT.sub(" ", _EXPONENTIAL.sub(" ", text), count=1)
    if (len(_WORDS.findall(text[:m.start()])) < 3
            or (len(_WORDS.findall(tail)) < 2 and not re.match(r"\. [A-Z][a-z]", tail))
            or re.search(r"[\x00-\x1f\\_$^{}=\ufffd]|\(\d+[a-z]?\)\s*$", remainder)):
        return None
    size = spans[0]["size"]
    if not 6 <= size <= 18 or any(abs(s["size"] - size) > size * .1 for s in spans):
        return None
    rendered = _line(spans, size, spans[0]["origin"][1])
    if (not rendered or _EXPONENTIAL.findall(rendered) != _EXPONENTIAL.findall(text)
            or _SAMPLE_COUNT.findall(rendered) != _SAMPLE_COUNT.findall(text)):
        return None
    return {**source, "verified_prose": True, "printed_comparison": rendered}, 1


def stacked_comparison(upper, lower):
    """The relation and tilde must have equal width and straddle one baseline."""
    if upper["c"] not in (">", "<") or lower["c"] != "∼":
        return ""
    a, b = upper["bbox"], lower["bbox"]
    height = a[3] - a[1]
    if (height < 4 or abs((b[3] - b[1]) - height) > .08 * height
            or max(abs(a[k] - b[k]) for k in (0, 2)) > .04 * height
            or not .22 <= (lower["origin"][1] - upper["origin"][1]) / height <= .46):
        return ""
    return r"\gtrsim" if upper["c"] == ">" else r"\lesssim"


class InlineProse:
    """The embedded font and raw characters are consulted lazily, once per page."""

    def __init__(self, page):
        self.page = page
        self.glyphs = None

    def _source(self, line):
        import fitz

        if self.glyphs is None:
            self.glyphs = {}
            self.sums = {p for _, p, name in _named_glyphs(self.page, {"P"}) if name == "summationtext"}
            if self.sums:
                data = get_pdf_text(self.page, "rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)
                for block in data["blocks"]:
                    for row in block.get("lines", ()):
                        bounds = tuple(row["bbox"])
                        self.glyphs[bounds] = row if bounds not in self.glyphs else None
        raw = self.glyphs.get(tuple(line["bbox"]))
        if not raw or len(raw["spans"]) != len(line["spans"]):
            return []
        fixed = []
        for span, run in zip(line["spans"], raw["spans"]):
            chars = run["chars"]
            if (span["text"] != "".join(c["c"] for c in chars) or span["font"] != run["font"]
                    or tuple(span["bbox"]) != tuple(run["bbox"])):
                return []
            ink = [c for c in chars if not c["c"].isspace()]
            if not ink:
                continue
            value = {**span, "origin": ink[0]["origin"], "ink": ink}
            if _EXTENSION.fullmatch(span["font"]):
                if (len(ink) != 1 or ink[0]["c"] != "P"
                        or _key(span["font"], ink[0]["origin"]) not in self.sums):
                    return []
                value.update(text="P", text_sum=True, bbox=ink[0]["bbox"])
            elif fixed and len(fixed[-1]["ink"]) == len(ink) == 1:
                last = fixed[-1]["ink"][0]
                if op := stacked_comparison(last, ink[0]):
                    top = fixed.pop()
                    x, y = last["origin"]
                    value.update(text=" $" + op + "$", bbox=top["bbox"],
                                 origin=(x, (y + ink[0]["origin"][1]) / 2))
            fixed.append(value)
        return fixed

    def _read(self, lines):
        source = lines[0]
        spans = source["spans"]
        if (not spans or source.get("verified_prose") or tuple(source["dir"]) != (1, 0)
                or len(spans) > 60):
            return None
        if not any(s["size"] < .83 * spans[0]["size"] for s in spans[1:]):
            return _inline_literals(source, spans)
        count = 1
        aside = False
        if any(s["text"].strip() == "P" and _EXTENSION.fullmatch(s["font"]) for s in spans):
            if len(_WORDS.findall("".join(s["text"] for s in spans))) < 4:
                return None
            spans = self._source(source)
            if not spans:
                return None
        elif (len(lines) >= 3 and len(lines[1]["spans"]) == 1 and len(spans) > 1
              and abs(spans[-1]["bbox"][0] - lines[1]["bbox"][0]) < .5
              and all(tuple(ln["dir"]) == (1, 0) and not ln.get("verified_prose") for ln in lines[:3])):
            merged = _rows(lines[:3])
            if len(merged) != 1:
                return None
            source, count = merged[0], 3
            spans = source["spans"]
        elif not any(s["text"].strip() in {"=", "<", ">", "≤", "≥"} for s in spans):
            # A complete parenthetical clause with a prose continuation can
            # contain multiple variables without being a separate equation.
            if not _ASIDE.match("".join(s["text"] for s in spans).lstrip()):
                return None
            aside = True

        text = "".join(s["text"] for s in spans)
        if (len(_WORDS.findall(text)) < 4 or re.search(r"[\x00-\x1f\\_$^{}\ufffd]|\(\d{1,3}[a-z]?\)\s*$",
                                                      text.replace(r"$\gtrsim$", "").replace(r"$\lesssim$", ""))):
            return None
        size = max(s["size"] for s in spans)
        if not 6 <= size <= 18:
            return None
        origins = Counter()
        for span in spans:
            if not span.get("text_sum") and span["size"] >= .9 * size:
                origins[round(span["origin"][1], 1)] += len(span["text"].strip())
        y, _ = origins.most_common(1)[0]
        rendered = _line(spans, size, y)
        if not re.search(r"\$[^$]{1,24}[_^]\{", rendered):
            return None
        if not (count > 1 or r"$\sum$" in rendered
                or (aside and rendered.partition(")")[0].count("$") >= 4)
                or re.search(r"\$[^$]+\$\s*[=<>≤≥]\s*[-−+]?\d", rendered)):
            return None
        return {**source, "verified_prose": True, "printed_comparison": rendered}, count

    def rows(self, lines):
        if len(lines) < 2:
            return lines
        try:
            if _CAPTION.match("".join(s["text"] for s in lines[0]["spans"]).strip()):
                return lines
            i, output = 0, []
            while i < len(lines):
                if result := self._read(lines[i:i+3]):
                    row, count = result
                    output.append(row)
                    i += count
                else:
                    output.append(lines[i])
                    i += 1
            return output
        except (AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError, OverflowError):
            return lines
