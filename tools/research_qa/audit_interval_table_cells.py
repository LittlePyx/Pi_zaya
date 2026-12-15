"""Compare a finished Markdown document with fixed physical cells, using a separate PDF text trace."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import hashlib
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

# Development controls only. No inferred boxes, font sizes or anchors from
# the product. Each line fixes page, body bounds, column cuts and row baselines
# in PDF points from the rendered pages and the printed glyph origins.
PAPER = "1807.06209"
CELLS = {
    1: (15, (74, 548.6, 532, 711.5), [166, 217, 308, 408, 453],
        [558.9, 568.9, 578.9, 588.8, 600, 610, 626, 636, 645.9, 655.9, 665.9, 675.8, 685.8, 695.7, 705.7]),
    2: (16, (48, 187, 558, 605), [118, 182, 245, 308, 379, 463],
        [198.3, 211.3, 223, 236, 250.3, 263.5, 279.1, 292.4, 306.9, 321.2, 335.7, 348.9, 361.9, 376.4, 390,
         404.4, 418.8, 431.8, 446.2, 459.4, 471.7, 483.5, 496.3, 510.5, 523.9, 538.5, 551.7, 568.1, 582.4, 596.7]),
    3: (22, (106, 151.6, 500, 188.2), [252, 286, 326, 364, 405, 438, 475], [162.9, 172.8, 182.8]),
    4: (40, (65, 112, 541, 195), [160, 228, 311, 419], [124, 134, 144, 155.2, 166.6, 176.5, 186.5]),
    5: (40, (46, 308, 560, 481), [138, 221, 294, 375, 434, 504],
        [319.3, 329.3, 339.3, 349.2, 359.2, 369.1, 379.1, 389.1, 400.3, 411.6, 421.6, 431.6, 441.5, 451.5, 461.4, 472.7]),
    6: (44, (40, 154, 299, 235), [122, 209], [164.2, 176.2, 189.9, 201.8, 213.8, 229.8]),
    7: (46, (53, 169, 553, 293), [145, 208, 268, 343, 416, 485],
        [180.4, 191.7, 203.1, 214.3, 225.9, 235.9, 247.2, 258.6, 269.9, 287.5]),
    8: (46, (87, 421, 519, 520), [179, 263, 347, 431], [433.1, 444.3, 455.7, 467, 478.6, 488.6, 498.6, 514.6]),
    9: (56, (309, 417, 563, 515), [363, 430, 498], [429.8, 439.8, 449.7, 459.7, 469.7, 479.6, 489.6, 499.5, 509.5]),
}
_COMBINATIONS = ["TT,TE,EE+lowE" + s for s in ("", "+lensing", "+lensing+BAO")]
_SURVEYS = ["Planck", "Planck+SNe+BAO", "Planck+BAO/RSD+WL"]
_LENSING = ["With CMB lensing / ", "Without CMB lensing / "]
HEADERS = {
    1: ["Parameter", "Plik best fit", "Plik [1]", "CamSpec [2]", "([2] − [1])/σ_{1}", "Combined"],
    2: ["Parameter", *(s + " / 68% limits" for s in ["TT+lowE", "TE+lowE", "EE+lowE", *_COMBINATIONS])],
    3: ["SPTpol spectrum", "N_{b}", *(prefix + term for prefix in ("Planck cosmology / ", "SPT cosmology / ")
                                      for term in ("χ^{2}_{min}", "N_{σ}")), "χ^{2}_{p}", "PTE"],
    4: ["Parameter", "TT+lowE", *_COMBINATIONS],
    5: ["Parameter(s)", "Ω_{b}h^{2}", "Ω_{c}h^{2}", "100θ_{MC}", "H_{0}", "n_{s}", "ln(10^{10}A_{s})"],
    6: ["Parameter", *_SURVEYS[1:]],
    7: ["Parameter", *(p + s for p in _LENSING for s in _SURVEYS)],
    8: ["Parameter", *(p + s for p in _LENSING for s in _SURVEYS[::2])],
    9: ["Parameter", "+ 1 mode", "+ 2 modes", "+ 3 modes"],
}


def _normal(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for name, glyph in {"sigma": "σ", "nu": "ν", "tau": "τ", "Lambda": "Λ", "times": "×"}.items():
        text = text.replace("\\" + name, glyph)
    return re.sub(r"\s+", "", text.replace("$", "").replace("{}", "")).replace("−", "-")


def _printed(trace: list, number: int) -> list[list[str]]:
    _, (x0, y0, x1, y1), cuts, baselines = CELLS[number]
    body = [[[] for _ in range(len(cuts) + 1)] for _ in baselines]
    for run in trace:
        for ordinal, _, origin, box in run["chars"]:
            x = (box[0] + box[2]) / 2
            y = origin[1]
            c = chr(ordinal)
            if c.isspace() or not (x0 < x < x1 and y0 < y < y1):
                continue
            i = min(range(len(baselines)), key=lambda j: abs(baselines[j] - y))
            col = bisect_right(cuts, x)
            # Dot leaders align row labels with the values. A decimal point is retained.
            sign = "^" if y < baselines[i] - .6 else "_" if y > baselines[i] + .6 else ""
            body[i][col].append((sign, c))

    def join(glyphs: list, label: bool) -> str:
        if label:
            while glyphs and glyphs[-1][1] == ".":
                glyphs.pop()
        out, level = "", ""
        for kind, c in glyphs:
            if level != kind:
                out += ("}" if level else "") + (kind + "{" if kind else "")
                level = kind
            out += c
        return _normal(out + ("}" if level else ""))

    return [[join(value, j == 0) for j, value in enumerate(row)] for row in body]


def compare(number: int, markdown: str, trace: list) -> dict:
    expected = [_normal(cell) for cell in HEADERS[number]]
    grid = _printed(trace, number)
    blocks = re.findall(r"(?m)(?:^[ \t]*\|[^\n]*\|[ \t]*(?:\n|$))+", markdown)
    matches = []
    for block in blocks:
        rows = [[_normal(cell) for cell in line.strip()[1:-1].split("|")] for line in block.splitlines()]
        if (len(rows) > 2 and rows[0] == expected and len(rows[1]) == len(expected)
                and all(re.fullmatch(r":?-{3,}:?", field) for field in rows[1])):
            matches.append(rows[2:])
    if len(matches) != 1 or len(matches[0]) != len(grid):
        raise ValueError(f"Table {number} missing, duplicated or has an incorrect shape/header")
    for i, (seen, wanted) in enumerate(zip(matches[0], grid), 1):
        if len(seen) != len(wanted):
            raise ValueError(f"Table {number} row {i} has an incorrect number of cells")
        for j, (actual, original) in enumerate(zip(seen, wanted), 1):
            if actual != original:
                raise ValueError(f"Table {number} row {i} column {j} changed: {actual!r} vs {original!r}")
    values = [value for row in grid for value in row[1:]]
    return dict(number=number, page=CELLS[number][0], rows=len(grid), headers=len(expected),
                filled=sum(map(bool, values)) + len(grid), blank=values.count(""),
                limits=sum("^{" in v and "_{" in v for v in values),
                digits=sum(c.isdigit() for v in values for c in v))


def audit(source: Path, markdown: Path) -> list[dict]:
    import fitz

    spec = load_plan(COLLECTIONS["heldout"])["sources"][PAPER]
    if hashlib.sha256(source.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("PDF edition mismatch")
    full = markdown.read_text(encoding="utf-8")
    pages = split_pages(full, spec["pages"])
    index = table_chunks_from_markdown(full, source_path=markdown.name, schema_version=1)
    seen = Counter((h["meta"].get("page_start"), h["meta"].get("table_number")) for h in index
                   if h["meta"].get("structured_kind") == "table_row")
    result = []
    with fitz.open(source) as doc:
        for number, (page, *_) in CELLS.items():
            item = compare(number, pages[page-1], doc[page-1].get_texttrace())
            if seen[page, number] != item["rows"]:
                raise ValueError(f"Table {number} row index disagrees with its printed page")
            result.append(item)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("markdown", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.pdf, args.markdown), indent=2))


if __name__ == "__main__":
    main()
