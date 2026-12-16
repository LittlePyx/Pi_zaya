"""Check the two-column physical table independently of production table detection."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb.table_index import table_chunks_from_markdown
from tools.research_qa.audit_multi_evidence import COLLECTIONS, load_plan

PAPER = "2009.01075"
PAGE = 4
# Pinned edition only. Inspect the page via a separate renderer, then identify
# the conflicting encodings by font and glyph ID, never by Unicode alone.
_INK = {("AdvP4C4E74", 4, "þ"): "+", ("AdvTTd0b5fdba.I", 3, "="): "/"}


def _body(items: list[tuple]) -> str:
    result = ""
    for level, group in groupby(sorted(items), lambda p: p[1] > 1):
        value = "".join(p[2] for p in group)
        result += "{}_{" + value + "}" if level else value
    return result


def _quantity(items: list[tuple]) -> str:
    high = sorted(p for p in items if p[1] < -2.3)
    low = sorted(p for p in items if p[1] > 2.3)
    main = [p for p in items if abs(p[1]) <= 2.3]
    if not high and not low and re.fullmatch(r"\d+\.\d+%", _body(main)):
        return _body(main)
    if not high or not low or high[0][2] != "+" or low[0][2] != "−" or abs(high[0][0] - low[0][0]) > .2:
        raise ValueError("Missing signed errors on the physical row")
    value = _body([p for p in main if p[0] < high[0][0]])
    suffix = _body([p for p in main if p[0] >= high[0][0]])
    up, down = ("".join(p[2] for p in row) for row in (high, low))
    return value + "^{" + up + "}_{" + down + "}" + suffix


def _physical(trace: list) -> list[list[str]]:
    # Independently measured fixed row centers, gutter and column edges.
    matrix = [[[], []] for _ in range(16)]
    header, counts = [], Counter()
    for run in trace:
        for code, gid, (x, y), _ in run["chars"]:
            if not 314 < x < 560 or not 455 < y < 713 or chr(code).isspace():
                continue
            token = chr(code)
            if y < 472:
                header.append((x, token))
                continue
            row = round((y - 483.5) / 15)
            dy = y - (483.5 + row * 15)
            if not 0 <= row < 16 or abs(dy) > 4 or 485 < x < 500:
                raise ValueError("Unexpected ink outside the pinned row geometry")
            face = (run["font"], gid, token)
            printed = _INK.get(face, token)
            counts["glyphs"] += 1
            counts[printed] += 1
            expected = 6.65 if abs(dy) > 1 else 9.5
            if abs(run["size"] - expected) > .08:
                raise ValueError("Main text or script size changed")
            matrix[row][int(x > 493)].append((x, dy, printed))
    if ("".join(c for _, c in sorted(header)) != "Parameter" or any(x > 485 for x, _ in header)
            or counts["glyphs"] != 522 or counts["+"] != 15 or counts["/"] != 1):
        raise ValueError("Recheck the printed signs and headings in this edition")
    return [[_body(left), _quantity(right)] for left, right in matrix]


def _plain(s: str) -> str:
    return re.sub(r"[\s$]", "", s)


def compare(markdown: str, trace: list) -> dict:
    body = re.split(r"<!--\s*kb_page:\s*4\s*-->", markdown)
    if len(body) != 2:
        raise ValueError("Expected one physical page marker")
    text = body[1].split("<!-- kb_page:", 1)[0]
    if text.count("**Table I.**") != 1 or "þ" in text.split("**Table I.**")[-1]:
        raise ValueError("Missing caption or broken text remaining beside table")
    rows = [s.strip() for s in text.splitlines() if s.startswith("|")]
    if len(rows) != 18 or _plain(rows[0]) != "|Parameter||" or _plain(rows[1]) != "|---|---|":
        raise ValueError("The right header must be empty, followed by sixteen observations")
    physical = _physical(trace)
    index = table_chunks_from_markdown(markdown, source_path="edition.md", schema_version=1)
    entries = [e for e in index if e["meta"].get("page_start") == PAGE
               and e["meta"].get("structured_kind") == "table_row"]
    if len(entries) != 16:
        raise ValueError("Expected sixteen bound source rows")
    checks = []
    for n, (original, row, entry) in enumerate(zip(physical, rows[2:], entries), 1):
        values = [_plain(x) for x in row[1:-1].split("|")]
        if not row.endswith("|") or values != original:
            raise ValueError(f"Changed value, sign, subscript or row label in row {n}")
        meta = entry["meta"]
        if (meta["page_end"] != PAGE or meta["table_row_index"] != n or meta["table_number"] != 0
                or meta["table_headers"] != ["Parameter", ""]
                or not meta["table_caption"].startswith("Table I.") or _plain(meta["table_row_label"]) != original[0]
                or not _plain(entry["text"]).endswith("=" + original[1])):
            raise ValueError(f"Wrong source, label or value in index row {n}")
        checks.append({"row": n, "page": PAGE, "digits": sum(v.isdigit() for v in "".join(original)),
                       "limits": original[1].count("^{"), "negative_center": original[1].startswith("−"),
                       "percent": original[1].endswith("%"), "scripts": "".join(original).count("{}_{"),
                       "sha256": sha256(row.encode()).hexdigest()})
    return dict(rows=len(checks), cells=2 * len(checks), glyphs=522, indexed=len(entries),
                limits=sum(row["limits"] for row in checks), checks=checks)


def _check_edition(pdf: Path) -> None:
    spec = load_plan(COLLECTIONS["heldout"])["sources"][PAPER]
    if sha256(pdf.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("This check requires the pinned edition")


def _selection(trace: list, width: float, height: float, quote: str, boxes: list) -> dict:
    if (len(boxes) != 2 or any(not (0 <= x < x + w <= 1 and 0 <= y < y + h <= 1) for x, y, w, h in boxes)
            or boxes[0][0] + boxes[0][2] >= boxes[1][0]):
        raise ValueError("Expected two separate cells in reading order")
    cells = [_plain(s) for s in quote[1:-1].split("|")]
    rows = _physical(trace)
    if not quote.startswith("|") or not quote.endswith("|") or rows.count(cells) != 1:
        raise ValueError("Expected a unique two-cell literal from the pinned grid")
    index = rows.index(cells)
    # Check all ink on the page, including punctuation, signs and both
    # baselines of the error pair. No center may fall under the wrong cell.
    counts = [0, 0]
    digits = alphanumeric = 0
    for run in trace:
        for code, gid, (x, y), (left, top, right, bottom) in run["chars"]:
            if chr(code).isspace():
                continue
            cx, cy = (left + right) / (2 * width), (top + bottom) / (2 * height)
            marked = [i for i, (a, b, w, h) in enumerate(boxes) if a <= cx <= a + w and b <= cy <= b + h]
            expected = 314 < x < 560 and abs(y - (483.5 + 15 * index)) <= 4
            if marked != ([int(x > 493)] if expected else []):
                raise ValueError("Missing, extra or misplaced ink in the two rendered cells")
            if expected:
                counts[marked[0]] += 1
                token = _INK.get((run["font"], gid, chr(code)), chr(code))
                digits += token.isdigit()
                alphanumeric += token.isalnum()
    if min(counts) == 0:
        raise ValueError("Both cells must contain ink")
    return dict(index=index + 1, glyphs=sum(counts), digits=digits, alphanumeric=alphanumeric)


def check_row(pdf: Path, page: int, quote: str, boxes: list) -> dict:
    import fitz

    if page != PAGE:
        raise ValueError("Unexpected physical page for the parameter grid")
    _check_edition(pdf)
    with fitz.open(pdf) as doc:
        sheet = doc[page - 1]
        return _selection(sheet.get_texttrace(), sheet.rect.width, sheet.rect.height, quote, boxes)


def audit(pdf: Path, markdown: Path) -> dict:
    import fitz

    _check_edition(pdf)
    with fitz.open(pdf) as doc:
        return compare(markdown.read_text(encoding="utf8"), doc[PAGE-1].get_texttrace())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("markdown", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.pdf, args.markdown), indent=2))
