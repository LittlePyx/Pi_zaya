"""Check the fixed PDFs' inline limits, operators, citation boxes and display crops offline.

The original rows and 28 crops use independent bounds from the pinned editions.
The additional numbered crops use separately reviewed output rectangles.
No current converter metadata supplies bounds to either pass.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.research_qa.audit_multi_evidence import COLLECTIONS, load_plan
from tools.research_qa.converted_evidence_audit import split_pages
from tools.research_qa.numbered_display_bounds import NUMBERED_CROPS


_PAPER = "2009.01075"
_ROWS = {
    1: [(106, 192.7, 506, 206.4), (106, 216.7, 506, 230.4),
        (106, 240.7, 506, 254.8), (106, 251.3, 187.5, 266.8)],
    5: [(315, 109.6, 560, 124), (315, 121.7, 560, 136.8), (315, 194.6, 560, 209.8), (315, 206.8, 560, 222.3)],
    6: [(52, 124.1, 297, 139.7), (52, 138, 115.3, 152.8), (52, 188.7, 297, 204.3),
        (52, 202.6, 297, 218.2), (52, 265, 297, 279.7), (52, 338.1, 297, 353.8),
        (315, 111.4, 559.5, 123.4), (315, 121.9, 560, 137.5), (315, 606.6, 559.5, 623.8)],
    7: [(52, 234.7, 297, 249.6), (52, 505.7, 297, 521.2), (52, 532.2, 297, 544.2),
        (52, 569.6, 297, 584.7), (315, 428.2, 560, 443.3), (315, 453.4, 560, 468.6)],
}
# Keep this later, separately inspected group out of the original row count.
_ASSIGNMENTS = {
    5: (315, 293, 560, 304),
    6: (52, 361, 297, 377),
    7: (315, 299, 560, 309),
    10: (76, 138, 250, 148),
}

# Visual inspection of the source established the full extent of each
# expression. Pixels are relative to the original page at 240 dpi.
_CROPS = [
    ("1802.01436", 4, "3", 373, 507, 1321, 138),
    ("1802.01436", 7, "11", 396, 390, 1298, 124),
    ("1806.07366", 15, "31", 398, 1416, 1298, 359),
    ("1807.06209", 13, "6", 1020, 1737, 873, 169),
    ("1807.06209", 14, "10", 1023, 1332, 875, 114),
    ("1807.06209", 30, "32", 1020, 1598, 873, 136),
    ("1807.06209", 30, "33", 1020, 2299, 873, 159),
    ("1807.06209", 34, "35", 1020, 1463, 873, 163),
    ("1807.06209", 38, "40a", 131, 2200, 873, 160),
    ("1807.06209", 38, "40b", 131, 2384, 873, 160),
    ("1807.06209", 38, "41", 1020, 610, 873, 171),
    ("1807.06209", 40, "45a", 1020, 2422, 873, 116),
    ("1807.06209", 49, "65", 1016, 1303, 877, 116),
    ("1807.06209", 50, "68", 1021, 2132, 879, 127),
    ("1807.06209", 51, "69", 131, 2080, 873, 133),
    ("1807.06209", 51, "70a", 1020, 891, 873, 128),
    ("1807.06209", 51, "70b", 1020, 1168, 874, 128),
    ("1807.06209", 53, "73", 131, 2226, 891, 160),
    ("1807.06209", 53, "74", 1020, 1577, 873, 195),
    ("1807.06209", 54, "77", 1020, 283, 873, 178),
    ("1807.06209", 54, "78", 1020, 479, 873, 177),
    ("1807.06209", 54, "79", 1020, 811, 873, 178),
    ("1807.06209", 54, "81", 1020, 2435, 873, 129),
    ("1807.06209", 55, "82", 131, 2192, 873, 128),
    ("1807.06209", 55, "83", 1020, 320, 873, 131),
    ("1807.06209", 69, "A.2", 1016, 2207, 877, 130),
    ("2001.01568", 3, "4", 1111, 1165, 720, 117),
    ("2010.08895", 5, "", 622, 2203, 796, 242),
]
# These mappings were read from rendered glyphs on these specific rows.
_SYMBOLS = str.maketrans({"ð": "(", "Þ": ")", "þ": "+", "¼": "=", "=": "/", ";": ",",
                          "−": "-", "–": "-", "\ufffd": "±"})
_TEX = re.compile(r"\$([^\n$]{1,64})\$")



def _projection(page: str):
    """Keep individual TeX directions, but turn every run back into printed characters."""
    parts, offsets, directions = [], [], []
    cursor = 0
    for m in _TEX.finditer(page):
        for i in range(cursor, m.start()):
            if not page[i].isspace():
                parts.append(page[i])
                offsets.append((i, i+1))
                directions.append("")
        view = m[1].replace(r"\chi", "χ").replace(r"\odot", "⊙").replace(r"\log", "log")
        level = ""
        for token in re.findall(r"[_^]\{|.", view):
            if token in ("_{", "^{"):
                level = token[0]
            elif token == "}":
                level = ""
            elif not token.isspace():
                parts.append(token)
                offsets.append(m.span())
                directions.append(level)
        cursor = m.end()
    for i in range(cursor, len(page)):
        if not page[i].isspace():
            parts.append(page[i])
            offsets.append((i, i+1))
            directions.append("")
    return "".join(parts), offsets, directions


_COLUMN_ROWS = {
    27: [(206, 739, 299, 750), (40, 750, 299, 761), (306, 500, 548, 510)],
    58: [(231, 739, 299, 750), (40, 750, 299, 761), (306, 718, 565, 750), (306, 750, 396, 761)],
}


def _column_quote(page, md: str, areas):
    """Count both clauses and every skipped plot label, independently of PDF block ownership."""
    import unicodedata

    from kb.pdf_passage_geometry import passage_geometry

    ink = _paint(page)
    indices = [i for a, b, c, d in areas for i, (_, x, y, _, _) in enumerate(ink)
               if a <= x < c and b <= y < d]
    printed = unicodedata.normalize("NFKC", "".join(ink[i][0] for i in indices))
    plain, positions, _ = _projection(md)
    if plain.count(printed) != 1:
        raise ValueError(f"Both clauses must be contiguous on page {page.number+1}")
    start = plain.index(printed)
    quote = md[positions[start][0]:positions[start+len(printed)-1][1]]
    kind, boxes = passage_geometry(page, quote)
    if kind != "passage":
        raise ValueError("Missing cross-column selection")
    _selection(page, ink, indices, boxes)
    for token in ("Figure", "except"):
        altered = quote[:len(quote)//2] + token + quote[len(quote)//2:]
        if passage_geometry(page, altered) != ("none", []):
            raise ValueError("Changed cross-column quote accepted")
    return dict(page=page.number+1, nonblank=len(indices), boxes=len(boxes), rejected=2,
                quote_sha256=sha256(quote.encode()).hexdigest())


def _paint(page):
    if page.rotation:
        raise ValueError("Unexpected rotation")
    return [(chr(code), (x+r)/2, (y+b)/2, baseline, run["size"])
            for run in page.get_texttrace() for code, _, (_, baseline), (x, y, r, b) in run["chars"]
            if not chr(code).isspace()]


def _selection(page, ink, indices, boxes):
    marked = set()
    for i, (_, x, y, _, _) in enumerate(ink):
        if any(b["x"] <= x/page.rect.width <= b["x"] + b["w"]
               and b["y"] <= y/page.rect.height <= b["y"] + b["h"] for b in boxes):
            marked.add(i)
    if marked != set(indices):
        raise ValueError("Missing or unrelated glyph centers in the highlight")


def _row(page, ink, md: str, region, *, assignment=False):
    from kb.pdf_passage_geometry import passage_geometry

    left, top, right, bottom = region
    indices = [i for i, (_, x, y, _, _) in enumerate(ink) if left <= x <= right and top <= y <= bottom]
    if not indices or indices != list(range(indices[0], indices[-1]+1)):
        raise ValueError("Physical row is not a contiguous paint sequence")
    row = [ink[i] for i in indices]
    printed = "".join(r[0] for r in row).translate(_SYMBOLS)
    plain, offsets, directions = _projection(md)
    if plain.count(printed) != 1:
        raise ValueError(f"Missing or repeated row on page {page.number+1} at {region}")
    a = plain.index(printed)
    b = a + len(printed)
    quote = md[offsets[a][0]:offsets[b-1][1]]
    baseline, size = max(((r[3], r[4]) for r in row), key=lambda item: item[1])
    for (_, _, _, y, font), level in zip(row, directions[a:b]):
        delta = (y-baseline)/size
        if level == "^":
            ok = -.5 < delta < -.2 and .6 < font/size < .8
        elif level == "_":
            ok = .12 < delta < .4 and .6 < font/size < .8
        else:
            ok = abs(delta) < .07 and .94 < font/size < 1.06
        if not ok:
            raise ValueError(f"Wrong script direction on page {page.number+1} at {region}")
    kind, boxes = passage_geometry(page, quote)
    if kind != "passage":
        raise ValueError("Incomplete passage match")
    _selection(page, ink, indices, boxes)
    errors = [quote[:m.start()]+wrong+quote[m.end():] for part, wrong in (
        ("±", "+"), ("^{+", "^{-"), ("_{-", "_{+"), ("s/n", "s=n"),
    ) for m in re.finditer(re.escape(part), quote)]
    if assignment:
        if "=" not in quote:
            raise ValueError("Printed equality did not survive")
        errors.extend(quote[:i]+wrong+quote[i+1:] for i, c in enumerate(quote)
                      for wrong in ({"=": ["¼", "/"], "/": ["="]}.get(c) or ()))
    if not errors or any(passage_geometry(page, bad)[0] == "passage" for bad in errors):
        raise ValueError("An altered symbol could verify")
    return dict(page=page.number+1, sha256=sha256(quote.encode()).hexdigest(), nonblank=len(row),
                limits=quote.count("^{+"), plus_minus=quote.count("±"), boxes=len(boxes), rejected=len(errors))

def _crop(page, md, path, tag, x, y, w, h):
    import fitz

    number = page.number + 1
    label = f"Equation ({tag})" if tag else "Equation"
    images = re.findall(
        rf"!\[{re.escape(label)} from the original PDF\]\(\./assets/(page_{number}_eq_[1-9]\d*\.png)\)", md
    )
    if len(images) != 1:
        raise ValueError(f"Missing or duplicate image for {label}")
    picture = fitz.Pixmap(str(path / "assets" / images[0]))
    scale = 72 / 240
    clip = fitz.Rect((x+.1)*scale, (y+.1)*scale, (x+w-.1)*scale, (y+h-.1)*scale)
    reference = page.get_pixmap(clip=clip, dpi=240, annots=False)
    if (picture.width != w or picture.height != h or reference.width != w or reference.height != h
            or picture.samples != reference.samples):
        raise ValueError(f"Crop differs from the original at {number}")
    return dict(paper=path.name, page=number, tag=tag, asset=images[0], width=w, height=h,
                sha256=sha256(picture.samples).hexdigest())


def _image_indices(root: Path, expected: list[dict]):
    assets = root / "assets"
    equations = json.loads((assets/"equation_index.json").read_text(encoding="utf-8"))["equations"]
    anchors = json.loads((assets/"anchor_index.json").read_text(encoding="utf-8"))["anchors"]
    names = {e["asset"] for e in expected}
    if names != {p.name for p in assets.glob("page_*_eq_*.png")} or len(names) != len(expected):
        raise ValueError(f"Unexpected set of printed equations in {root.name}")
    for item in expected:
        name, page, tag = item["asset"], item["page"], item["tag"]
        hits = [r for r in equations if r.get("asset_name") == name]
        links = [r for r in anchors if r.get("asset_name") == name]
        if len(hits) != 1 or len(links) != 1:
            raise ValueError(f"Missing or ambiguous equation index for {name}")
        eq, link = hits[0], links[0]
        number = int(tag) if tag.isdecimal() else 0
        if (eq.get("evidence_status") != "image_only" or eq["normalized_tex"] or eq["equation_markdown"]
                or eq["equation_number"] != number or (link.get("number") or 0) != number
                or link["kind"] != "equation" or link.get("conversion_fallback_kind") != "equation_image"
                or any(r["page_start"] != page or r["page_end"] != page or (r.get("equation_tag") or "") != tag
                       for r in (eq, link))
                or any(eq[k] != link[k] for k in ("anchor_id", "block_id", "line_start", "line_end"))):
            raise ValueError(f"Incorrect printed equation metadata for {name}")
        item["anchor"] = link["anchor_id"]


def audit(pdf_dir: Path, converted_dir: Path) -> dict:
    import fitz

    sources = load_plan(COLLECTIONS["heldout"])["sources"]
    rows, crops, across_columns, assignments = [], [], [], []
    numbered = []
    for key in sorted({_PAPER, *(item[0] for item in _CROPS + NUMBERED_CROPS)}):
        spec = sources[key]
        path = pdf_dir / f"{key}.pdf"
        if sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"Unexpected edition of {key}")
        root = converted_dir / key
        pages = split_pages((root/"output.md").read_text(encoding="utf-8"), spec["pages"])
        with fitz.open(path) as doc:
            if key == "1807.06209":
                across_columns.extend(_column_quote(doc[n-1], pages[n-1], areas)
                                      for n, areas in _COLUMN_ROWS.items())
            if key == _PAPER:
                for n, area in _ASSIGNMENTS.items():
                    page = doc[n-1]
                    assignments.append(_row(page, _paint(page), pages[n-1], area, assignment=True))
                for n, regions in _ROWS.items():
                    page = doc[n-1]
                    ink = _paint(page)
                    rows.extend(_row(page, ink, pages[n-1], region) for region in regions)
            for bounds_list, output in [(_CROPS, crops), (NUMBERED_CROPS, numbered)]:
                for paper, n, tag, *bounds in bounds_list:
                    if paper == key:
                        output.append(_crop(doc[n-1], pages[n-1], root, tag, *bounds))
    for key in sources:
        _image_indices(converted_dir / key, [r for r in crops + numbered if r["paper"] == key])
    totals = {k: sum(row[k] for row in rows) for k in ("limits", "plus_minus", "nonblank", "boxes", "rejected")}
    if totals["limits"] != 27 or totals["plus_minus"] != 2:
        raise ValueError("Missing printed limits or operators")
    return dict(paper=_PAPER, rows=rows, crops=crops, totals=totals, columns=across_columns,
                assignments=assignments, numbered_crops=numbered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", required=True, type=Path)
    parser.add_argument("--converted-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.pdf_dir, args.converted_dir), sort_keys=True))


if __name__ == "__main__":
    main()
