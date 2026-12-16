"""Offline proof of the numbered confidence results of one pinned PDF.

The inventory was made from the printed pages, including an image-only ratio.
Require the original text, signs, script placement and paint-order glyph centres
independently of the converter's block and row grouping.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.research_qa.audit_multi_evidence import COLLECTIONS, load_plan
from tools.research_qa.audit_pdf_glyphs import check_centers
from tools.research_qa.audit_printed_notation import _selection
from tools.research_qa.converted_evidence_audit import split_pages
from tools.research_qa.printed_script_audit import project, summation_origins


_KEY = "1807.06209"
_TAGS = {
    11: "4", 13: "5", 14: "7 8a 8b 9 11 12", 16: "14", 17: "15 16 17 18 19 20", 18: "21",
    19: "22 23 24", 27: "31a 31b", 31: "34", 35: "36a 36b", 36: "37a 37b", 38: "39", 39: "42", 40: "43 44",
    41: "46a 46b 47a", 42: "47b", 43: "50", 44: "51", 48: "58a 58b 59a 59b 60a 60b 61 62a 62b 63a 63b",
    49: "66a 66b", 50: "67a 67b", 52: "71 72a 72b", 54: "76a 76b 80a 80b", 55: "84a 84b", 59: "86a 86b 86c 87a 87b",
    60: "89a 89b 89c",
}


def _canonical(text):
    return "".join(unicodedata.normalize("NFKC", text).replace("−", "-").split())


def _sequence(page):
    operators = summation_origins(page)
    ink, plain, positions = [], [], []
    for run in page.get_texttrace():
        for code, _, pt, (x, y, r, b) in run["chars"]:
            c = "P" if (run["font"], pt) in operators else chr(code)
            if c.isspace():
                continue
            text = _canonical(c)
            positions.extend([len(ink)] * len(text))
            plain.append(text)
            ink.append((c, (x+r)/2, (y+b)/2, pt[1], run["size"]))
    return ink, "".join(plain), positions


def _changes(text):
    yield re.sub(r"\([1-9]\d*[a-z]?\)$", "(9999)", text)
    yield re.sub(r"\d+(?= ?%)", "87", text)
    yield re.sub(r"(?<=[=<])([^0-9]*)(\d+)", r"\g<1>9876", text, count=1)
    if "%" not in text:
        yield re.sub(r"\b[a-zA-Z]{3,}\b(?=[^$]*\)\D+\(\d+[a-z]?\)$)", "changed", text, count=1)
        yield re.sub(r"(?<=\()\d+(?=,)", "987", text, count=1)
    yield text.replace("±", "+").replace("<", ">")
    yield text.replace("^{+", "^{-", 1)
    yield text.replace("_{", "^{", 1)
    yield text.replace(r"$\sum$", "X")
    yield re.sub(r"(?<=%, )([A-Za-z])", "Z", text, count=1)


def _check(pdf, page, tag, quote, sequence):
    from kb.pdf_passage_geometry import passage_geometry

    ink, source, positions = sequence
    projected, _, _ = project(quote)
    expected = _canonical(projected)
    number = page.number + 1
    if "$" in projected or not expected or source.count(expected) != 1:
        raise ValueError(f"Missing or repeated physical expression on page {number}, tag {tag}")
    a = source.index(expected)
    indices = positions[a:a+len(expected)]
    kind, boxes = passage_geometry(page, quote)
    if kind != "passage":
        raise ValueError(f"Could not locate {tag} on page {number}")
    _selection(page, ink, indices, boxes)
    check = check_centers(pdf, number, quote, [[b[k] for k in "xywh"] for b in boxes])
    changes = sorted(set(_changes(quote)) - {quote})
    for altered in changes:
        if passage_geometry(page, altered) != ("none", []):
            raise ValueError(f"Accepted altered measurement on page {number}, tag {tag}")
    return dict(page=number, tag=tag, quote_sha256=sha256(quote.encode()).hexdigest(),
                nonblank=len(set(indices)), rejected=len(changes), boxes=len(boxes), **check)


def audit(pdf_dir, converted_dir):
    import fitz

    spec = load_plan(COLLECTIONS["heldout"])["sources"][_KEY]
    pdf = pdf_dir / f"{_KEY}.pdf"
    if sha256(pdf.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("Unexpected edition")
    root = converted_dir / _KEY
    pages = split_pages((root/"output.md").read_text(encoding="utf-8"), spec["pages"])
    def read(name):
        return json.loads((root/"assets"/f"{name}_index.json").read_text(encoding="utf-8"))

    equations = read("equation")["equations"]
    anchors = read("anchor")["anchors"]
    rows = []
    with fitz.open(pdf) as doc:
        for number, tags in _TAGS.items():
            page = doc[number-1]
            sequence = _sequence(page)
            for tag in tags.split():
                records = [r for r in equations if r.get("equation_tag") == tag]
                if len(records) != 1:
                    raise ValueError(f"Missing or repeated tag {tag}")
                entry = records[0]
                quote = entry["equation_markdown"]
                if (entry["page_start"] != number or entry["page_end"] != number
                        or quote not in pages[number-1].splitlines() or not quote.endswith(f"({tag})")
                        or entry["equation_number"] != (int(tag) if tag.isdecimal() else 0)):
                    raise ValueError(f"Mismatched equation metadata for {tag}")
                match = [a for a in anchors if a["anchor_id"] == entry["anchor_id"]]
                if (len(match) != 1 or match[0].get("page_start") != number
                        or match[0].get("equation_tag") != tag):
                    raise ValueError(f"Missing source anchor for {tag}")
                rows.append(_check(pdf, page, tag, quote, sequence))
    fields = ("nonblank", "rejected", "superscripts", "subscripts", "summations", "boxes", "digits")
    return dict(paper=_KEY, rows=rows, totals={k: sum(r.get(k, 0) for r in rows) for k in fields})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", required=True, type=Path)
    parser.add_argument("--converted-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.pdf_dir, args.converted_dir), sort_keys=True))
