"""Check the grouped columns of GraphCast Table 5 against independently measured glyphs."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb.table_index import table_chunks_from_markdown
from tools.research_qa.audit_multi_evidence import COLLECTIONS, load_plan
from tools.research_qa.converted_evidence_audit import split_pages


PAPER = "2212.12794"
# Page 50, in physical PDF points. These cuts and baselines are independent
# of the converter's table detector, line grouping and script reconstruction.
_PARENT_CUTS = (137, 267, 386)
_CUTS = (137, 197, 235, 267, 310, 354, 386, 446, 484)
_BASELINES = [128.72, 142.67, *(156.61 + i * 13.5537 for i in range(39))]


def _normal(s: str) -> str:
    value = unicodedata.normalize("NFKC", s).replace("−", "-").replace("$", "").replace("{}", "")
    return re.sub(r"\s+", "", value)


def _printed(trace: list) -> list[list[str]]:
    raw = [[[] for _ in range(4 if i == 0 else 10)] for i in range(41)]
    for span in trace:
        for code, _, origin, box in span["chars"]:
            x, y = (box[0] + box[2]) / 2, origin[1]
            if not (79 < x < 516 and 119 < y < 676) or chr(code).isspace():
                continue
            row = min(range(len(raw)), key=lambda i: abs(_BASELINES[i] - y))
            col = bisect_right(_PARENT_CUTS if row == 0 else _CUTS, x)
            delta = y - _BASELINES[row]
            if abs(delta) < .7:
                script = ""
            elif -4.6 < delta < -3.3 and row >= 2:
                script = "^"
            elif 1.6 < delta < 2.6 and row == 1:
                script = "_"
            else:
                raise ValueError(f"Unexpected baseline in printed row {row} column {col}")
            raw[row][col].append((x, script, chr(code)))

    def render(cell: list) -> str:
        text = ""
        for script, group in groupby(sorted(cell), key=lambda t: t[1]):
            value = "".join(c for _, _, c in group)
            text += script + "{" + value + "}" if script else value
        return _normal(text)

    parents, children, *body = [[render(c) for c in row] for row in raw]
    header = [parents[0] + "/" + children[0]]
    header.extend(parents[1 + i // 3] + "/" + metric for i, metric in enumerate(children[1:]))
    if not all(parents + children) or not all(all(row) for row in body):
        raise ValueError("Missing printed glyphs")
    return [header, *body]


def _check(page: str, printed: list[list[str]], rows: list[dict]) -> dict:
    grid = [[_normal(c) for c in line.strip()[1:-1].split("|")]
            for line in page.splitlines() if line.strip().startswith("|") and line.strip().endswith("|")]
    if len(grid) != 41 or grid.pop(1) != ["---"] * 10 or grid != printed:
        raise ValueError("Markdown columns, labels, script positions or values differ from the PDF")
    if len(rows) != 39:
        raise ValueError("Expected exactly 39 indexed rows")
    header = grid[0]
    for i, (values, hit) in enumerate(zip(grid[1:], rows), 1):
        meta = hit["meta"]
        if (meta["page_start"] != 50 or meta["page_end"] != 50 or meta["table_row_index"] != i
                or _normal(meta["table_row_label"]) != values[0]
                or list(map(_normal, meta["table_headers"])) != header
                or not meta["table_caption"].startswith("Table 5. Detailed significance test results")):
            raise ValueError(f"Incorrect physical page, caption or headers for row {i}")
        pairs = ";".join(k + "=" + v for k, v in zip(header[1:], values[1:]))
        if not _normal(hit["text"]).endswith(header[0] + ":" + values[0] + "." + pairs):
            raise ValueError(f"Indexed facts differ from the printed cells in row {i}")
    return dict(page=50, table=5, columns=len(header), rows=len(rows), values=sum(len(r) - 1 for r in grid[1:]),
                powers=sum("^{" in value for r in grid[1:] for value in r), subscripts=sum("_{" in h for h in header),
                grid_sha256=sha256(json.dumps(grid, ensure_ascii=False).encode()).hexdigest())


def audit(pdf: Path, markdown: Path) -> dict:
    import fitz

    spec = load_plan(COLLECTIONS["heldout"])["sources"][PAPER]
    if sha256(pdf.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("PDF edition mismatch")
    full = markdown.read_text(encoding="utf-8")
    pages = split_pages(full, spec["pages"])
    if "page_47_table_" in pages[46]:
        raise ValueError("An image was assigned to a narrative mention")
    with fitz.open(pdf) as doc:
        printed = _printed(doc[49].get_texttrace())
    index = table_chunks_from_markdown(full, source_path=markdown.name, schema_version=1)
    rows = [h for h in index if h["meta"].get("table_number") == 5 and h["meta"].get("structured_kind") == "table_row"]
    return _check(pages[49], printed, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("markdown", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.pdf, args.markdown), indent=2))
