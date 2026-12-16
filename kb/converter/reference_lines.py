"""Locate complete bibliography entries using the physical PDF, before text is flattened."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import re

from kb.pdf_page_access import get_pdf_text

from kb.reference_sections import publisher_byline
from .pdf_reference_text import _line_text_from_dict_line, _looks_two_column, is_reference_running_line, reference_blocks

HEADING = re.compile(r"^(?:r\s*eferences?|b\s*ibliography|参考文献)\s*[:：]?$", re.I)
NUMBER = re.compile(r"^\[\s*(\d{1,4})\s*\]\s*(?=\S)")
END = re.compile(
    r"^(?:[A-Z0-9]+[.)]?\s+)?(?:a\s*ppendi(?:x|ces)|supplement(?:ary|al)?\s+"
    r"(?:materials?|information)|acknowledg(?:e)?ments?|data availability|author contributions|"
    r"online methods|publisher.s note|affiliations)\b|^(?:附录|补充材料)", re.I,
)
_YEAR = re.compile(r"(?<!\d)(?:18|19|20)\d\d[a-z]?(?!\d)|\barXiv:|\bdoi:|https?://", re.I)
_FOLIO = re.compile(r"^(?:\d{4,9}-)?\d{1,4}$")


@dataclass(frozen=True)
class Line:
    page: int
    column: int
    x: float
    y: float
    size: float
    text: str


@dataclass(frozen=True)
class Entry:
    number: int
    lines: list[Line]

    @property
    def text(self) -> str:
        return join_lines([r.text for r in self.lines])


def join_lines(lines: list[str]) -> str:
    """Join physical wraps, never the internal hyphens in a line."""
    text = "\n".join(lines)
    text = re.sub(r"(?<=[a-z]{2})-\n(?=[a-z]{2})", "", text)
    text = re.sub(r"(?<=\d)([-–—])\n(?=\d)", r"\1", text)
    text = re.sub(r"(https?:\S*[/.:])\n(?=\S)", r"\1", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def page_lines(page, number: int) -> list[Line]:
    """Keep baselines within their own column, including split links and venue names."""
    import fitz

    width, height = page.rect.width, page.rect.height
    data = get_pdf_text(page, "dict", flags=fitz.TEXTFLAGS_TEXT)
    rows = []
    for block in reference_blocks(page, data):
        for row in block.get("lines", []):
            x, y, right, bottom = row["bbox"]
            value = _line_text_from_dict_line(row)
            if not value or right <= x or bottom <= y:
                continue
            edge = y < height * .06 or bottom > height * .93
            if edge and (_FOLIO.match(value) or is_reference_running_line(value)):
                continue
            rows.append((y, x, right, bottom, value))
    if len(rows) > 2400:
        return []
    dual = _looks_two_column(rows, width)
    # A few fragments at either end of long URLs are not a second column.
    if dual and sum(x < .32 * width and r > .7 * width for _, x, r, _, _ in rows) > len(rows) / 4:
        dual = False
    groups = defaultdict(list)
    for y, x, right, bottom, value in rows:
        wide = x < width * .32 and right > width * .7
        col = 0 if not dual else 2 if wide else int(x >= width * .485)
        groups[col].append(Line(number, col, x, y, bottom - y, value))
    lines = []
    for col, regions in sorted(groups.items()):
        # Some PDF engines output a separate line for every font or link.
        batch: list[Line] = []
        for item in sorted(regions, key=lambda r: (r.y, r.x)):
            if batch and item.y - batch[0].y > min(3.0, batch[0].size * .28):
                lines.append(_merge(batch))
                batch = []
            batch.append(item)
        if batch:
            lines.append(_merge(batch))
    return lines


def _merge(batch: list[Line]) -> Line:
    if len(batch) == 1:
        return batch[0]
    group = sorted(batch, key=lambda r: r.x)
    first = group[0]
    value = " ".join(r.text for r in group)
    return Line(first.page, first.column, first.x, first.y, max(r.size for r in batch), value)


def without_headers(pages: dict[int, list[Line]]) -> dict[int, list[Line]]:
    """Require repeated header evidence before ignoring a running title."""
    heads = Counter(text for lines in pages.values() for text in {r.text for r in lines if r.y < 70})
    return {p: [r for r in lines if not (r.y < 70 and heads[r.text] >= 2
                                        and not NUMBER.match(r.text) and not HEADING.match(r.text))]
            for p, lines in pages.items()}


def _margin(rows: list[Line]) -> float | None:
    # A hanging indent consists of two supported left edges. Body paragraphs
    # in the opposite alignment are rejected by the entry checks below.
    positions = Counter(round(r.x) for r in rows)
    pairs = [(a, b) for a, n in positions.items() if n >= 2
             for b, m in positions.items() if 4 <= b - a <= 31 and m >= 2]
    if not pairs:
        return None
    edge, second = max(pairs, key=lambda pair: positions[pair[0]] + positions[pair[1]])
    if sum(min(abs(x - edge), abs(x - second)) <= 2 for x in positions.elements()) < .85 * len(rows):
        return None
    return edge


def locate_entries(lines: list[Line], *, numbered: bool) -> list[Entry]:
    """Require a whole numbered run or repeated, dated hanging-indented entries."""
    margins: dict[tuple[int, int], float | None] = {}
    if not numbered:
        groups = defaultdict(list)
        for row in lines:
            groups[row.page, row.column].append(row)
        margins = {key: _margin(values) for key, values in groups.items()}
        if any(m is None for m in margins.values()):
            return []
    entries: list[Entry] = []
    for row in lines:
        if END.match(row.text) or publisher_byline(row.text):
            return []
        if numbered:
            label = NUMBER.match(row.text)
            if label and int(label[1]) != len(entries) + 1:
                return []
            start = bool(label)
        else:
            edge = margins[row.page, row.column]
            start = edge is not None and abs(row.x - edge) <= 2
        if start:
            entries.append(Entry(len(entries) + 1, [row]))
        elif entries:
            entries[-1].lines.append(row)
        else:
            return []
    if not 3 <= len(entries) <= 2000:
        return []
    texts = [entry.text for entry in entries]
    if (sum(bool(_YEAR.search(t)) for t in texts) < 0.78 * len(entries)
            or any(len(t) < 12 or len(t) > 5000 for t in texts)):
        return []
    return entries
