"""Reject headings embedded in a printed paragraph, listing, equation or masthead."""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

_CODE = re.compile(r"(?:[A-Za-z] +){4}")
_STEP = re.compile(r"1\. .{40,}:")
_YEAR = re.compile(r"\d{4} *\)\. +[A-Z]")
_TAIL = re.compile(r"(\d{1,3}) +\((\d{1,4})\) +[a-z].{20,} +\((\d{1,4})\)")


def body_hint(title: str) -> bool:
    return bool("©" in title or _CODE.match(title) or _STEP.fullmatch(title)
                or _YEAR.match(title) or _TAIL.fullmatch(title))


def _key(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split()).replace("’", "'")


@dataclass(frozen=True, slots=True)
class _Line:
    block: int
    text: str
    x: float
    y: float
    size: float
    face: str


def _rows(blocks: list[dict]) -> list[_Line]:
    rows = []
    for number, block in enumerate(blocks):
        for line in block.get("lines", ()):
            spans = line["spans"]
            value = "".join(s["text"] for s in spans).strip()
            if not value:
                continue
            if line.get("dir", (1, 0)) != (1, 0) or not all(s.get("origin") for s in spans):
                # Keep a hard boundary, including on pages with a vertical archive stamp.
                rows.append(_Line(-1, "", 0, 0, 0, ""))
                continue
            main = max(spans, key=lambda s: len(s["text"]))
            rows.append(_Line(number, value, line["bbox"][0], main["origin"][1], main["size"], main.get("font", "")))
    return rows


def _like(a: _Line, b: _Line) -> bool:
    return bool(a.face and a.face == b.face and 0 < a.size * .94 <= b.size <= a.size * 1.06)


def _continuation(rows: list[_Line], i: int, key: str) -> bool:
    if not i or i + 1 >= len(rows):
        return False
    prev, line, following = rows[i - 1:i + 2]
    if (not prev.block == line.block == following.block or prev.text.count("(") <= prev.text.count(")")
            or not _like(line, prev) or not _like(line, following)):
        return False
    if any(abs(p.x - line.x) > line.size or not .8 <= abs(p.y - line.y) / line.size <= 1.5
           for p in (prev, following)) or not prev.y < line.y < following.y:
        return False
    joined = line.text + following.text
    if re.search(r"[a-z]-$", line.text) and following.text[0].islower():
        joined = line.text[:-1] + following.text
    return _key(joined) == key


def _step(rows: list[_Line], i: int) -> bool:
    if not i:
        return False
    first, lead = rows[i], rows[i - 1]
    if (not lead.text.endswith(":") or not _like(first, lead)
            or not 1 < (first.x - lead.x) / first.size < 5 or not 0 < first.y - lead.y < 4 * first.size):
        return False
    # Require two subsequent numbers at the same indentation in body type.
    expected = 2
    y = first.y
    for other in rows[i + 1:i + 18]:
        if other.x < first.x - first.size or other.y < first.y or other.y > first.y + 14 * first.size:
            return False
        if abs(other.x - first.x) < first.size * .4 and re.match(r"\d+\. ", other.text):
            if other.y <= y or not _like(first, other) or not other.text.startswith(f"{expected}. "):
                return False
            if expected == 3:
                return True
            expected, y = 3, other.y
    return False


def _comment(rows: list[_Line], i: int, key: str) -> bool:
    line = rows[i]
    if not line.text.startswith("# ") or line.size <= 0:
        return False
    prior = " ".join(p.text for p in rows[max(i - 4, 0):i] if p.block == line.block)
    if not re.search(r"\b(?:def|class)\s+[\w ]+\(.*\)\s*:$", prior):
        return False
    value = _key(line.text[1:])
    for p in rows[i + 1:i + 20]:
        if p.block != line.block or not _like(line, p):
            break
        if abs(p.y - line.y) > line.size * .25:
            return (value == key and p.text.startswith("#") and abs(p.x - line.x) < line.size * .5
                    and .8 < (p.y - line.y) / line.size < 1.6)
        value += _key(p.text)
    return False


def _tail(rows: list[_Line], i: int, title: re.Match) -> bool:
    if int(title[3]) != int(title[2]) + 1 or not i or i + 2 >= len(rows):
        return False
    digit, label = rows[i:i + 2]
    if (digit.text != title[1] or label.text != f"({title[2]})" or digit.block != label.block
            or not 0 < digit.size < .85 * label.size or not 0 < digit.y - label.y < label.size
            or label.x - digit.x < 2 * label.size
            or not any(p.block == label.block and "=" in p.text for p in rows[max(0, i - 8):i])):
        return False
    value = digit.text + label.text
    for row in rows[i + 2:i + 12]:
        if not label.y < row.y < label.y + label.size * 8:
            return False
        value += row.text
        if row.text == f"({title[3]})":
            return _like(label, row) and abs(label.x - row.x) < label.size and _key(value) == _key(title[0])
    return False


def _masthead(rows: list[_Line], key: str, lines: list[str], i: int, height: float) -> bool:
    if not re.fullmatch(r"<!--\s*kb_page:\s*1\s*-->", lines[0].strip()) or any(s.strip() for s in lines[1:i]):
        return False
    title = next((s for s in lines[i + 1:] if s.strip()), "")
    if not title.startswith("# ") or not rows or rows[0].block != 0:
        return False
    banner = [r for r in rows if r.block == 0]
    if len(banner) >= len(rows) or _key("".join(p.text for p in banner)) != key:
        return False
    heading = rows[len(banner)]
    return (max(p.y for p in banner) < min(.14 * height, heading.y - heading.size)
            and max(p.size for p in banner) < heading.size * .8 and _key(title[2:]) == _key(heading.text))


def body_fragments(blocks: list[dict], lines: list[str], titles: dict[int, str], height: float) -> dict[int, str]:
    """Only the Markdown prefix may be removed. Require one unambiguous source match."""
    candidates = {i: s for i, s in titles.items() if body_hint(s)}
    if not candidates:
        return {}
    rows = _rows(blocks)
    printed = "\n".join(p.text if p.block >= 0 else "\0" for p in rows)
    exact = _key(printed)
    joined = _key(re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", printed))
    reasons = {}
    for i, title in candidates.items():
        key = _key(title)
        if (sum(_key(t) == key for t in titles.values()) != 1
                or max(exact.count(key), joined.count(key)) != 1):
            continue
        if "©" in title and _masthead(rows, key, lines, i, height):
            reasons[i] = "masthead"
            continue
        tail = _TAIL.fullmatch(title)
        year, step, code = _YEAR.match(title), _STEP.fullmatch(title), _CODE.match(title)
        hits = []
        for j, row in enumerate(rows):
            if year and _YEAR.match(row.text) and _continuation(rows, j, key):
                hits.append("continuation")
            elif step and _key(row.text) == key and _step(rows, j):
                hits.append("list_step")
            elif code and _comment(rows, j, key):
                hits.append("code_comment")
            elif tail and _tail(rows, j, tail):
                hits.append("equation_tail")
        if len(hits) == 1:
            reasons[i] = hits[0]
    return reasons
