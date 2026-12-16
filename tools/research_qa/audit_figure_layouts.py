"""Check caption identity, PNG fidelity and unrepresented ink, independently.

Starts with all source pages, including pages with zero output figures.
A label checks the figure number, physical page and first 24 alphanumerics
(or the complete shorter title). Frame coverage uses rendered outer clipping
rectangles on a subset of pages and cannot certify every caption or diagram.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.research_qa.audit_figure_panels import _caption_start
from tools.research_qa.audit_multi_evidence import COLLECTIONS, _pages, load_plan

# Consecutive numeric labels and outer PDF frames, fixed per edition.
_COUNTS = {
    "1802.01436": (14, 12), "1806.07366": (10, 2), "1807.06209": (46, 55),
    "2001.01568": (15, 13), "2009.01075": (5, 11), "2010.08895": (6, 0),
    "2202.11214": (15, 1), "2212.12794": (53, 50),
}
_APPENDIX = re.compile(r"^Fig(?:ure)?\.?\s+([A-Z]\.\d+)\.\s+(.+)", re.I)


def _label(line):
    text = re.sub(r"^\w\s+(?=Fig(?:ure)?\.?\s+\d)", "", line.strip(), flags=re.I)
    if m := _APPENDIX.fullmatch(text.replace("*", "")):
        return m[1], _caption_start("Figure 1. " + m[2])[1]
    n, prefix = _caption_start(text)
    return str(n), prefix


def _roster(paper, pages):
    entries = {}
    for n, text in enumerate(pages, 1):
        for line in text.splitlines():
            tag, words = _label(line)
            if tag == "0" or len(words) < 4:
                continue
            if tag in entries or len(words) < 13:
                raise ValueError(f"Ambiguous printed label in {paper} p{n}")
            entries[tag] = (n, words)
    wanted = {str(i+1) for i in range(_COUNTS[paper][0])}
    if paper == "1807.06209":
        wanted.update(("A.1", "A.2"))
    if set(entries) != wanted:
        raise ValueError(f"Check the original labels of {paper}")
    return entries


def _frames(page):
    import fitz

    regions = set()
    for path in page.get_drawings(extended=True):
        # An open sequence of lines can be a clipping half-plane for
        # grid strokes. Its enclosing box can span other figures and prose.
        if path["type"] == "clip" and len(path["items"]) == 1 and path["items"][0][0] in ("re", "qu"):
            box = path["scissor"]
            if box.width > 120 and 60 < box.height < page.rect.height * .88 and page.rect.contains(box):
                regions.add(tuple(box))
    rectangles = [fitz.Rect(q) for q in sorted(regions)]
    return [r for r in rectangles if not any(s != r and s.contains(r) for s in rectangles)]


def _coverage(page, frame, crops):
    import fitz
    import numpy as np

    image = page.get_pixmap(clip=frame, dpi=144, alpha=False)
    pixels = np.frombuffer(image.samples, dtype=np.uint8).reshape(image.height, image.width, 3)
    ink = pixels.min(axis=2) < 217
    count = int(ink.sum())
    for box in crops:
        part = box & frame
        if not part.is_empty:
            left, top, right, bottom = (part * fitz.Matrix(2, 2)).irect
            ink[max(0, top-image.y):bottom-image.y, max(0, left-image.x):right-image.x] = False
    return {"pixels": count, "missed": int(ink.sum()), "bounds": list(frame)}


def _photo(page, asset_dir, row):
    import fitz

    name = row["asset_name"]
    if not re.fullmatch(rf"page_{page.number + 1}_fig_[1-9]\d*\.png", name):
        raise ValueError("Wrong page or file name")
    clip = fitz.Rect(row["crop_bbox"])
    if clip.is_empty or not page.rect.contains(clip):
        raise ValueError(f"Invalid crop {name}")
    actual = fitz.Pixmap(str(asset_dir/name))
    reference = page.get_pixmap(clip=clip, dpi=320)
    same = (reference.width == actual.width and reference.height == actual.height
            and reference.n == actual.n and reference.samples == actual.samples)
    return clip, {"asset": name, "pixels_match": same, "sha256": sha256(actual.samples).hexdigest()}


def audit(pdf_dir: Path, converted_dir: Path, *, report_only=False) -> dict:
    import fitz

    labels, photos, frames = [], [], []
    sources = load_plan(COLLECTIONS["heldout"])["sources"]
    if set(sources) != set(_COUNTS):
        raise ValueError("Unexpected collection")
    for paper, spec in sources.items():
        source = pdf_dir / f"{paper}.pdf"
        roster = _roster(paper, _pages(source, spec))
        folder = converted_dir / paper / "assets"
        items = json.loads((folder / "figure_index.json").read_text(encoding="utf-8"))["figures"]
        indexed = defaultdict(list)
        if len({r["asset_name"] for r in items}) != len(items):
            raise ValueError(f"Repeated image IDs for {paper}")
        for row in items:
            if not 1 <= row["page"] <= spec["pages"]:
                raise ValueError(f"Wrong page for {paper}")
            indexed[row["page"]].append(row)
        identified = set()
        with fitz.open(source) as doc:
            for n, page in enumerate(doc, 1):
                clips = []
                if indexed[n]:
                    # Load the original embedded bitmaps before rendering,
                    # as in the converter. MuPDF's first decode affects scaling.
                    page.get_text("dict")
                for row in indexed[n]:
                    clip, photo = _photo(page, folder, row)
                    tag, prefix = _label(row.get("caption") or "")
                    number = int(tag) if tag.isdigit() else None
                    valid = (roster.get(tag) == (n, prefix) and row.get("fig_no") == number
                             and row.get("paper_figure_number") == number and bool(row.get("caption_block_id")))
                    photos.append(dict(paper=paper, page=n, tag=tag, caption_match=valid, **photo))
                    if valid:
                        identified.add(tag)
                    # A frame covered by a corrupt file is not represented.
                    if photo["pixels_match"]:
                        clips.append(clip)
                for frame in _frames(page):
                    frames.append(dict(paper=paper, page=n, **_coverage(page, frame, clips)))
        if sum(f["paper"] == paper for f in frames) != _COUNTS[paper][1]:
            raise ValueError(f"Unexpected outer frames for {paper}")
        labels.extend(dict(paper=paper, page=n, tag=tag, matched=tag in identified)
                      for tag, (n, _) in roster.items())
    totals = dict(labels=len(labels), matched=sum(r["matched"] for r in labels),
                  photos=len(photos), same=sum(r["pixels_match"] for r in photos),
                  captions=sum(r["caption_match"] for r in photos), frames=len(frames),
                  incomplete=sum(r["missed"] > 0 for r in frames),
                  pixels=sum(r["pixels"] for r in frames), missed=sum(r["missed"] for r in frames))
    if not report_only and (totals["matched"] != len(labels) or totals["incomplete"]
                            or totals["same"] != len(photos) or totals["captions"] != len(photos)):
        raise ValueError(f"Verify source figures and anchors {totals}")
    return dict(totals=totals, labels=labels, photos=photos, frames=frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", required=True, type=Path)
    parser.add_argument("--converted-dir", required=True, type=Path)
    parser.add_argument("--report-only", action="store_true", help="Measure an older conversion with known defects")
    print(json.dumps(audit(**vars(parser.parse_args())), sort_keys=True))
