"""Check ruled PDF cells, including printed numeric punctuation, against final single-page Markdown.

Only applies to the simple aligned grids recognized in the frozen public paper
fixtures. A match does not prove superscript placement, units or meaning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from statistics import median
import sys
import unicodedata
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa import audit_default_local_turns as offline


_SYMBOLS = frozenset(".,+-±×/÷%‰<>≤≥")
_FROZEN_GRIDS = {
    "mixed": {
        "1706.06978": (6,), "1309.4385": (7,), "1512.03385": (8,), "2010.11929": (5, 13, 14, 17),
        "self2self": (7, 8), "noisier2noise": (6, 6, 7),
    },
    "heldout": {"1806.07366": (3,), "2001.01568": (5, 6), "2202.11214": (7, 24, 24)},
}


def _signature(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).replace("−", "-")
    return "".join(c for c in normalized if c.isalnum() or c in _SYMBOLS)


def _printed_rows(page, box: tuple) -> list[list[str]]:
    """Independently read glyph centres and the native text lines in the physical rectangle."""
    import fitz

    left, top, right, bottom = box
    blocks = page.get_text("rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)["blocks"]
    lines = []
    for block in blocks:
        for line in block.get("lines", ()):
            chars, baselines = [], []
            for span in line["spans"]:
                for glyph in span["chars"]:
                    x0, y0, x1, y1 = glyph["bbox"]
                    if left < (x0 + x1) / 2 < right and top < (y0 + y1) / 2 < bottom:
                        chars.append(glyph["c"])
                        if glyph["c"].strip():
                            baselines.append(float(glyph["origin"][1]))
            value = _signature("".join(chars))
            if value:
                x0 = line["bbox"][0]
                lines.append((x0, median(baselines), value))
    rows: list[list[tuple]] = []
    for item in sorted(lines, key=lambda t: t[1]):
        if not rows or item[1] - rows[-1][0][1] > 2:
            rows.append([])
        rows[-1].append(item)
    if not rows:
        return []
    starts = [x for x, _, _ in sorted(rows[0])]
    # If every data row has one more cell, verify that the first body
    # column lies wholly left of the header starts. Keep the corner empty.
    if len(rows) >= 4 and len(starts) >= 2 and all(len(r) == len(starts) + 1 for r in rows[1:]):
        data = [sorted(r) for r in rows[1:]]
        if not all(r[0][0] < starts[0] - 3 and r[1][0] > r[0][0] + 3 for r in data):
            raise ValueError("Ambiguous leading cell")
        rows[0].append((min(r[0][0] for r in data), 0, ""))
        starts = [x for x, _, _ in sorted(rows[0])]
    result = []
    for row in rows:
        values = [s for _, _, s in sorted(row)]
        if len(values) != len(starts):
            # A two-column specification can continue in the right column.
            # Verify its position instead of collapsing the missing label.
            if len(starts) != 2 or len(row) != 1 or abs(row[0][0] - starts[1]) > 2:
                raise ValueError("Unresolved column position in the source grid")
            values.insert(0, "")
        result.append(values)
    return result


def _verify(markdown: str, printed: list[list[str]], number: int) -> dict:
    from kb.converter.tables import split_markdown_table_cells

    if re.findall(r"<!-- kb_page: (\d+) -->", markdown) != [str(number)]:
        raise ValueError("Unexpected physical page")
    # Compare within a single Markdown table. A repeated header, two partial
    # grids or prose containing the same numbers must not stand in for the cells.
    matches = 0
    for block in re.findall(r"(?m)(?:^[ \t]*\|[^\n]*\|[ \t]*(?:\n|$))+", markdown):
        lines = block.splitlines()
        if len(lines) < 3:
            continue
        divider = split_markdown_table_cells(lines[1])
        if not divider or not all(re.fullmatch(r"\s*:?-{3,}:?\s*", c) for c in divider):
            continue
        parsed = [[_signature(c) for c in split_markdown_table_cells(line)] for line in (lines[0], *lines[2:])]
        matches += int(len(divider) == len(parsed[0]) and parsed == printed)
    if not printed or matches != 1:
        raise ValueError(f"Expected one exact cell sequence on page {number}, got {matches}")
    text = "".join("".join(row) for row in printed)
    return {"rows": len(printed), "cells": sum(bool(c) for row in printed for c in row),
            "alphanumeric": sum(c.isalnum() for c in text), "digits": sum(c.isdigit() for c in text),
            "symbols": sum(c in _SYMBOLS for c in text)}


def audit(root: Path, folder: Path, collection: str) -> dict:
    import fitz

    from kb.converter.config import ConvertConfig
    from kb.converter.pipeline import PDFConverter
    from kb.converter.table_source_lines import simple_ruled_tables
    from kb.converter.tables import _page_maybe_has_table_from_dict

    plan, folders = offline._fixture(collection)
    scanned, results = 0, []
    for key, spec in plan["sources"].items():
        path = folder / folders.get(key, "") / f"{key}.pdf"
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"Wrong edition of {key}")
        with fitz.open(path) as doc:
            if len(doc) != spec["pages"]:
                raise ValueError(f"Wrong page count for {key}")
            for page in doc:
                if not re.search(r"(?im)^\s*table\s+[a-z]?\d+[:.\s]", page.get_text()):
                    continue
                raw = page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
                if not _page_maybe_has_table_from_dict(raw):
                    continue
                scanned += 1
                boxes = [box for box, _ in simple_ruled_tables(page, raw)]
                if not boxes:
                    continue
                number = page.number + 1
                out = root / f"{key}-{number}"
                config = ConvertConfig(
                    pdf_path=path, out_dir=out, translate_zh=False, start_page=page.number, end_page=number,
                    skip_existing=False, keep_debug=False, llm=None, speed_mode="no_llm",
                )
                with redirect_stdout(sys.stderr):
                    PDFConverter(config).convert(str(path), str(out))
                text = (out / "output.md").read_text(encoding="utf-8")
                for i, box in enumerate(boxes, 1):
                    checked = _verify(text, _printed_rows(page, box), number)
                    results.append({"paper": key, "page": number, "grid": i, "box": box, **checked})
    expected = sorted((k, page) for k, pages in _FROZEN_GRIDS[collection].items() for page in pages)
    observed = sorted((row["paper"], row["page"]) for row in results)
    if scanned != {"mixed": 57, "heldout": 25}[collection] or observed != expected:
        raise ValueError(f"Check changed sample coverage: {scanned} eligible pages, {len(results)} ruled tables")
    return {"collection": collection, "eligible_pages": scanned, "verified": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", required=True, type=Path)
    parser.add_argument("--collection", choices=("mixed", "heldout"), required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="pi-zaya-ruled-") as tmp:
        root = Path(tmp).resolve()
        with patch.dict(os.environ, offline._environment(root), clear=True), offline._local_network():
            with patch("dotenv.load_dotenv", return_value=False):
                result = audit(root, args.pdf_dir.resolve(strict=True), args.collection)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
