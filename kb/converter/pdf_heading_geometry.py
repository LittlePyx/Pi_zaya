"""Check whether a complete Markdown heading is physically inside a plot or a formula."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
import unicodedata


_TICK = re.compile(r"[−+-]?\d+(?:\.\d+)?(?:[kM]|e[+-]?\d+)?")
_LABEL = re.compile(r"[A-Z\d][\w.−+/-]*(?: +[\w.−+/-]+){1,5}")
_CAPTION = re.compile(r"^(?:Fig\.|Figure)\s+(\d{1,4})\s*[.|:]")
_PAIR = re.compile(r"\d{1,3} *[,·] *\d{1,3}")
_LIMIT = re.compile(r"Z +[a-zA-Z] +[a-zA-Z]{1,10}")
_BRACE = re.compile(r"\d+ *\.{3} *[A-Za-z] +.{4,68}")
_INLINE = re.compile(r"[A-Z] +(?:\. +[A-Z]|\d+ +\d+ .*?\) +[a-z]).{18,135}")
_EXTENSION = re.compile(r"(?:cmex|txex)\w*", re.I)


def geometry_hint(text: str, figures: bool) -> bool:
    return bool(_PAIR.fullmatch(text) or _BRACE.fullmatch(text) or _LIMIT.fullmatch(text)
                or _INLINE.fullmatch(text) or (figures and len(text) <= 64 and _LABEL.fullmatch(text)))


def _key(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split()).replace("−", "-")


@dataclass(frozen=True, slots=True)
class _Row:
    block: int
    text: str
    spans: list[dict]
    direction: tuple
    left: float
    top: float
    right: float
    bottom: float

    @property
    def size(self) -> float:
        return max(s["size"] for s in self.spans)

    @property
    def middle(self) -> float:
        return (self.left + self.right) / 2


def _rows(blocks: list[dict]) -> list[_Row]:
    result = []
    for n, block in enumerate(blocks):
        for line in block.get("lines", ()):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if spans:
                text = "".join(s["text"] for s in spans).strip()
                result.append(_Row(n, text, spans, tuple(line.get("dir", ())), *line["bbox"]))
    return result


def _ticks(rows: list[_Row], *, vertical: bool) -> bool:
    if len(rows) < 2:
        return False
    size = rows[0].size
    if any(r.direction != (1, 0) or abs(r.size - size) > .15 or not _TICK.fullmatch(r.text) for r in rows):
        return False
    steady = [r.right if vertical else r.top for r in rows]
    positions = [-r.top if vertical else r.middle for r in rows]
    gaps = [b - a for a, b in zip(positions, positions[1:])]
    return (max(steady) - min(steady) < .25 * size and min(gaps) > size
            and max(gaps) - min(gaps) < .3 * size and len({r.text for r in rows}) == len(rows))


def _plot_item(rows: list[_Row], a: int, b: int, size: float) -> str:
    parts = rows[a:b]
    first, last = parts[0], parts[-1]
    if first.block != last.block or max(r.size for r in parts) > 1.25 * size:
        return ""
    # A vertical variable beside its tick marks, or its horizontal counterpart.
    if len(parts) == 1 and a >= 2:
        pair = rows[a-2:a]
        if (first.direction == (0, -1) and _ticks(pair, vertical=True)
                and 0 < pair[0].left - first.right < first.size
                and pair[1].top < (first.top + first.bottom) / 2 < pair[0].bottom + first.size):
            return "vertical"
        if (first.direction == (1, 0) and first.block == pair[0].block and _ticks(pair, vertical=False)
                and pair[0].left < first.middle < pair[1].right and 0 < first.top - pair[0].top < 2 * first.size):
            return "horizontal"
        return ""
    if any(r.direction != (1, 0) for r in parts):
        return ""
    if (len(parts) == 3 and _ticks(parts[:2], vertical=False) and _ticks(rows[b-1:b+2], vertical=True)
            and 0 < first.left - last.right < 2 * size and 0 < first.top - last.top < 3 * size):
        return "corner"
    if (len(parts) >= 4 and _ticks(parts[:-1], vertical=False) and last.size < .85 * size
            and abs(last.middle - (first.middle + parts[-2].middle) / 2) < last.size
            and 0 < last.top - first.top < 2 * last.size and last.text[0].isalpha()):
        return "axis"
    if (len(parts) == 2 and a >= 2 and _ticks(rows[a-2:a+1], vertical=True)
            and re.fullmatch(r"\d+[-−]\d+", last.text) and last.size < .8 * size
            and 0 < last.left - first.right < 2 * first.size and abs(first.top - last.top) < first.size):
        return "range"
    if (len(parts) == 2 and all(re.fullmatch(r"[A-Za-z][\w-]{1,25}", r.text) for r in parts)
            and abs(first.left - last.left) < .1 * first.size and first.size == last.size <= size
            and first.size < last.top - first.top < 2 * first.size):
        return "legend"
    return ""


def _plot(rows: list[_Row], hits: list[tuple[int, int]], captions: list[int]) -> bool:
    kinds = set()
    for a, b in hits:
        end = next((p for p in captions if p >= b), None)
        if end is None or end - a > 180 or rows[end].top <= max(r.bottom for r in rows[a:b]):
            return False
        near = rows[max(0, a - 22):min(end, b + 22)]
        if sum(bool(_TICK.fullmatch(r.text)) for r in near) < 4:
            return False
        kinds.add(_plot_item(rows, a, b, rows[end].size))
    if len({(round(rows[a].left), round(rows[a].top)) for a, _ in hits}) != len(hits):
        return False
    if kinds == {"legend"}:
        labels = [rows[a] for a, _ in hits]
        return (len(labels) >= 3 and max(r.top for r in labels) - min(r.top for r in labels) < 1
                and all(y.left - x.right > x.size for x, y in zip(labels, labels[1:])))
    if kinds <= {"vertical", "horizontal"}:
        return len(hits) >= 2 and "vertical" in kinds
    return kinds in ({"axis"}, {"corner"}) or (kinds == {"range"} and len(hits) >= 2)


def _fractions(rows: list[_Row], a: int, b: int, bars: list) -> bool:
    # Extraction can join the first denominator to the second numerator.
    if b - a > 2:
        return False
    u = rows[a - 1].spans[-1]
    p = [s for r in rows[a:b] for s in r.spans]
    down = rows[b]
    if len(p) != 3 or len(u["text"].strip()) != 1 or not u["text"].strip().isalnum():
        return False
    left, op, right = p
    if (op["text"].strip() not in {",", "·"} or not left["text"].strip().isdigit()
            or not right["text"].strip().isdigit() or not down.text[0].isdigit()):
        return False
    size = left["size"]
    if any(abs(s["size"] - size) > .2 for s in [u, right, down.spans[0]]):
        return False
    top, low = u["origin"][1], left["origin"][1]
    if not (top < op["origin"][1] < low and .8 * size < low - top < 1.6 * size
            and abs(low - down.spans[0]["origin"][1]) < .5):
        return False
    origin, edge = left["bbox"][0], left["bbox"][2]
    end = down.spans[0]["bbox"][2] if b == a + 1 else down.right
    # Leading synthetic spaces can borrow the previous baseline. Check
    # both rules and both endpoints rather than using that baseline.
    if (abs(u["bbox"][0] - origin) > 1 or abs(u["bbox"][2] - edge) > 1
            or not edge < op["bbox"][0] < down.left or right["bbox"][2] > end + 1):
        return False
    x = right["bbox"][2] if b == a + 1 else (right["bbox"][0] + right["bbox"][2]) / 2
    if abs(x - (end if b == a + 1 else down.middle)) > 1:
        return False
    marks = [r for r in bars if top < r.y0 < op["origin"][1]]
    return any(abs(r.x0 - origin) < 1 and abs(r.x1 - edge) < 1
               and any(abs(s.x0 - down.left) < 1 and abs(s.x1 - end) < 1 and abs(s.y0 - r.y0) < .3
                       for s in marks) for r in marks)


def _extension(span: dict) -> bool:
    return bool(_EXTENSION.fullmatch(span.get("font", "")))


def _inline(rows: list[_Row], a: int, b: int, after: str) -> bool:
    """Prose that starts inside a printed superscript or radical."""
    lead, line, end = rows[a-1], rows[a], rows[b-1]
    if line.block != end.block or not -.01 <= line.left - lead.right < .25 * line.size:
        return False
    first, last = line.spans[0], end.spans[-1]
    x, y = first["origin"]
    if (b == a + 2 and lead.block == line.block and after == "$$" and len(line.spans) == 2
            and re.fullmatch(r"[A-Z]", first["text"]) and re.match(r"\. +[A-Z]", line.spans[1]["text"])):
        body = line.spans[1]
        size = body["size"]
        return (any(c in lead.text for c in "∂∇") and .5 * size < first["size"] < .8 * size
                and .3 * size < body["origin"][1] - y < .8 * size
                and 0 < end.left < x - size and bool(body.get("font")) and body.get("font") == last.get("font")
                and abs(last["size"] - size) < .25 and .8 * size < last["origin"][1] - body["origin"][1] < 1.5 * size)
    if (b != a + 3 or len(lead.spans) != 1 or not _extension(lead.spans[0]) or lead.text != "p"
            or not re.match(r"\) +[a-z]", last["text"]) or abs(last["origin"][1] - y) > .3):
        return False
    size = first["size"]
    high, low = line.spans[-1], rows[a+1].spans[0]
    return (0 < size and abs(last["size"] - size) < .25 and .6 * size < y - lead.spans[0]["origin"][1] < size
            and high["text"].strip().isdigit() and low["text"].strip().isdigit()
            and .5 * size < high["size"] < .85 * size and abs(high["size"] - low["size"]) < .15
            and high["origin"][1] < y < low["origin"][1] and abs(high["origin"][0] - low["origin"][0]) < .2 * size)


def _math(rows: list[_Row], a: int, b: int, label: str, bars: list, prev: str, following: str) -> bool:
    inline = _INLINE.fullmatch(label)
    nearby = rows[a-1:b if inline else b+1]
    if (not a or (not inline and b >= len(rows)) or any(r.direction != (1, 0) for r in nearby)
            or any(not s.get("origin") or not s.get("bbox") for r in nearby for s in r.spans)):
        return False
    if inline:
        return _inline(rows, a, b, following)
    lead, line, tail = rows[a-1], rows[a], rows[b]
    if _PAIR.fullmatch(label):
        return bool(bars) and _fractions(rows, a, b, bars)
    if b != a + 1:
        return False
    if _LIMIT.fullmatch(label) and following == "$$" and len(line.spans) == 3:
        symbol, upper, sub = line.spans
        lower = tail.spans[0]
        size = symbol["size"]
        return (_extension(symbol) and symbol["text"] == "Z" and 1 <= len(tail.spans) <= 2
                and 0 <= line.left - lead.right < size and size < lead.bottom - line.top < 3 * size
                and .6 * size < upper["size"] < .8 * size and .4 * size < sub["size"] < .6 * size
                and abs(lower["size"] - upper["size"]) < .2 and abs(tail.left - symbol["bbox"][2]) < 1
                and 2 * size < lower["origin"][1] - symbol["origin"][1] < 2.6 * size)
    if _key(prev) == "|{z}" and _key(lead.text) == "|{z}" and _BRACE.fullmatch(label):
        return (all(map(_extension, lead.spans)) and line.size < .8 * lead.size
                and lead.left < line.left < line.right < lead.right and abs(lead.middle - line.middle) < 1
                and lead.size < line.spans[0]["origin"][1] - lead.spans[0]["origin"][1] < 1.5 * lead.size
                and abs(tail.left - lead.right) < 1 and tail.text.startswith(")"))
    return False


def geometry_fragments(page, blocks: list[dict], lines: list[str], titles: dict[int, str],
                       figures: set[str]) -> dict[int, str]:
    candidates = {i: t for i, t in titles.items() if geometry_hint(t, bool(figures))}
    if not candidates:
        return {}
    rows = _rows(blocks)
    if len(rows) > 2000:
        return {}
    captions = [j for j, r in enumerate(rows) if (m := _CAPTION.match(r.text)) and m[1] in figures]
    # All occurrences must span entire printed lines and have the same
    # physical explanation. A duplicate in a paragraph vetoes the edit.
    counts = Counter(_key(t) for t in titles.values())
    tokens = [_key(r.text) for r in rows]
    text = "".join(tokens)
    offsets, pos = {0: 0}, 0
    for n, token in enumerate(tokens, 1):
        pos += len(token)
        offsets[pos] = n
    edits = {}
    bars = []
    if any(_PAIR.fullmatch(s) for s in candidates.values()):
        try:
            bars = [d["rect"] for d in page.get_drawings()
                    if d["type"] == "s" and d["rect"].height < .1 and d["rect"].width > 2]
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            bars = []
        if len(bars) > 512:
            bars = []
    for i, label in candidates.items():
        key = _key(label)
        if counts[key] != 1 or not 1 <= text.count(key) <= 12:
            continue
        found = list(re.finditer(re.escape(key), text))
        if any(m.start() not in offsets or m.end() not in offsets for m in found):
            continue
        hits = [(offsets[m.start()], offsets[m.end()]) for m in found]
        if captions and _plot(rows, hits, captions):
            edits[i] = "chart"
        elif geometry_hint(label, False):
            prev = next((s for s in reversed(lines[max(0, i-4):i]) if s.strip()), "")
            after = next((s for s in lines[i+1:i+5] if s.strip()), "")
            if all(_math(rows, a, b, label, bars, prev, after) for a, b in hits):
                edits[i] = "equation"
    return edits
