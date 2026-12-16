"""Check the eight pinned PDFs against cached crops, Markdown, figure and reading anchors."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa.audit_converted_outputs import snapshot
from tools.research_qa.audit_multi_evidence import COLLECTIONS, _pages, load_plan

# Physical numbers in crop-file order, not the order of the Markdown captions.
# These are manual checks on the editions in the batch 26 protocol only.
_PRINTED = {
    "1806.07366": {19: (10,) * 3},
    "1807.06209": {8: (2, 2), 18: (7, 7), 20: (8, 9), 23: (12,) * 3, 26: (15,) * 3, 44: (31, 31)},
    "2001.01568": {8: (7, 8), 11: (11, 11)},
    "2212.12794": {
        6: (2, 2), 8: (3,) * 4, 33: (7, 7), 38: (10,) * 4, 39: (11,), 46: (12,) * 4,
        48: (13,) * 4, 49: (14,) * 4, 52: (15,) * 4, 67: (30,) * 4, 72: (34,) * 4,
        79: (38, 38), 81: (39, 39), 84: (42,) * 3, 85: (43,) * 3,
    },
}
# A later inspection of wrapped captions and narrative mentions. Keep the
# original set of 68 positions unchanged and publish the two counts separately.
_EXTRA = {
    "1806.07366": {7: (7, 6)},
    "1807.06209": {34: (22,) * 4},
    "2009.01075": {5: (2, 3, 3)},
    "2202.11214": {27: (13,)},
}
# These older caption links were checked after comparing all the retained
# assets against the prior index. Neither group above includes these pages.
_RETAINED = {"2212.12794": {87: (44, 44), 95: (50, 50)}}
_CACHE_COUNTS = {
    "1802.01436": 13, "1806.07366": 23, "1807.06209": 53, "2001.01568": 19,
    "2009.01075": 7, "2010.08895": 6, "2202.11214": 16, "2212.12794": 82,
}
_RECONSTRUCTED = {
    "1802.01436": 15, "1806.07366": 12, "1807.06209": 59, "2001.01568": 20,
    "2009.01075": 7, "2010.08895": 6, "2202.11214": 16, "2212.12794": 101,
}
_OMIT = {
    "1802.01436": {(6, 2): "duplicate"},
    "1807.06209": {(51, 2): "body"},
    "2009.01075": {(10, 1): "line"},
    "2212.12794": {(71, 2): "duplicate", **{(n, 2): "colour_scale" for n in (92, 93, 94, 96, 97, 98)}},
}
_IMAGE = re.compile(r"!\[[^\]]*\]\(\./assets/(page_\d+_fig_\d+\.png)\)")
_LABEL = re.compile(r"^fig(?:ure)?\.?\s*(\d+)\s*[.:|]\s*(.*)", re.I)


def _caption_start(text: str) -> tuple[int, str]:
    value = unicodedata.normalize("NFKC", text.strip().replace("*", ""))
    match = _LABEL.match(value)
    if not match:
        return 0, ""
    # The same Greek glyph can be exported as a TeX command in a
    # verified inline subscript. Keep the 24-character check intact.
    label = re.sub(r"\\[Ss]igma(?![a-zA-Z])", "σ", match[2])
    return int(match[1]), "".join(c for c in label if c.isalnum()).casefold()[:24]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _check_page(root: Path, number: int, expected: tuple[int, ...], original: str, rows: list[dict]) -> None:
    if not expected:
        return
    assets = [f"page_{number}_fig_{i}.png" for i in range(1, len(expected) + 1)]
    # On some pages a single axis variable shares a text line with the caption.
    printed = {_caption_start(re.sub(r"^\w\s+(?=Fig(?:ure)?\.?\s+\d)", "", line, flags=re.I))
               for line in original.splitlines()}
    if {r["asset_name"] for r in rows} != set(assets):
        raise ValueError(f"Missing or extra panel in {root.name} p{number}")
    if len({_digest(root / "assets" / asset) for asset in assets}) != len(expected):
        raise ValueError(f"Repeated crop in {root.name} p{number}")
    for row in rows:
        name = row["asset_name"]
        target = expected[assets.index(name)]
        start = _caption_start(str(row.get("caption") or ""))
        if (row.get("fig_no") != target or row.get("paper_figure_number") != target
                or start[0] != target or len(start[1]) < 16 or start not in printed):
            raise ValueError(f"Caption or figure number differs from {root.name} {name}")
        if expected.count(target) > 1 and row.get("asset_name_alias"):
            raise ValueError(f"Ambiguous panel alias in {root.name} {name}")


def _inspect(root: Path, sources: list[str], *, reconstructed: bool = False) -> list[dict]:
    paper = root.name
    assets = root / "assets"
    lines = (root / "output.md").read_text(encoding="utf-8").splitlines()
    markers = [i for i, line in enumerate(lines, 1) if re.fullmatch(r"<!-- kb_page: \d+ -->", line.strip())]
    images = [m[1] for line in lines for m in _IMAGE.finditer(line)]
    anchors = {b["block_id"]: b for b in _load(assets / "anchor_index.json")["anchors"]}
    items = _load(assets / "figure_index.json")["figures"]
    records = {r["asset_name"]: r for r in items}
    if (len(markers) != len(sources) or Counter(images) != Counter(records.keys())
            or len(items) != len(records) or set(images) != {f.name for f in assets.glob("page_*_fig_*.png")}
            or any(len({r[k] for r in items}) != len(items) for k in ("figure_block_id", "figure_id"))):
        raise ValueError(f"Check page markers, links or identities for {paper}")

    def anchor_line(block_id: str, page: int) -> int:
        line = int(anchors[block_id]["line_start"])
        if not 1 <= line <= len(lines) or bisect_right(markers, line) != page:
            raise ValueError(f"Off-page block in {paper} p{page}")
        return line

    output = []
    for n, original in enumerate(sources, 1):
        extra = _EXTRA.get(paper, {}).get(n, ())
        rechecked = _RETAINED.get(paper, {}).get(n, ())
        expected = _PRINTED.get(paper, {}).get(n, ()) or extra or rechecked
        # Preserve the original positions and denominator for comparisons.
        added = reconstructed and (
            (paper == "1807.06209" and n == 26)
            or (paper == "2212.12794" and n in (33, 38, 46, 48, 49, 52, 67, 72))
        )
        if added:
            expected += (expected[0],)
        same_page = [r for r in items if r["page"] == n]
        _check_page(root, n, expected, original, same_page)
        page_dir = root / ".conversion_cache" / "pages" / f"{n:05d}"
        cached = {a["name"]: a["sha256"] for a in _load(page_dir / "entry.json")["assets"]
                  if re.fullmatch(rf"page_{n}_fig_\d+\.png", a["name"])}
        if not {r["asset_name"] for r in same_page}.issubset(cached):
            raise ValueError(f"Missing page cache in {paper} p{n}")
        for name, digest in sorted(cached.items()):
            path = page_dir / "assets" / name
            if _digest(path) != digest:
                raise ValueError(f"Corrupt crop in {paper} {name}")
            index = int(path.stem.split("_")[-1])
            omit = _OMIT.get(paper, {}).get((n, index))
            row = records.get(name)
            entry = dict(paper=paper, page=n, crop=index, sha256=digest, retained=bool(row),
                         omitted_reason=omit, number_checked=bool(expected and not extra and not rechecked
                                                                  and not (added and index == len(expected))),
                         extra_checked=bool(extra), previously_linked=bool(rechecked))
            output.append(entry)
            if omit:
                if row or (omit == "duplicate" and digest != cached[f"page_{n}_fig_1.png"]):
                    raise ValueError(f"Unexpected panel in {paper} {name}")
                continue
            if not row or row["page"] != n or digest != _digest(assets / name):
                raise ValueError(f"Lost or replaced image in {paper} {name}")
            line = anchor_line(row["figure_block_id"], n)
            if name not in _IMAGE.findall(lines[line - 1]):
                raise ValueError(f"Wrong image anchor in {paper} {name}")
            caption = row.get("caption_block_id")
            caption_line = anchor_line(caption, n) if caption else None
            if (reconstructed or expected or (paper == "1807.06209" and n == 70)) and not caption_line:
                raise ValueError(f"No printed caption anchor in {paper} {name}")
            if caption_line:
                end = int(anchors[caption]["line_end"])
                if not caption_line <= end <= len(lines) or bisect_right(markers, end) != n:
                    raise ValueError(f"Caption crosses the page boundary in {paper} {name}")
                block = lines[caption_line - 1:end]
                label = _caption_start(str(row.get("caption") or ""))
                if label[0]:
                    if label not in {_caption_start(s) for s in block} or label[0] != row.get("paper_figure_number"):
                        raise ValueError(f"Wrong caption anchor in {paper} {name}")
                elif paper == "1807.06209" and n in (70, 72):
                    tag = "A.1" if n == 70 else "A.2"
                    if row.get("paper_figure_number") or not any(f"**Figure {tag}.**" in s for s in block):
                        raise ValueError("Mistaken identity for the appendix figure")
                else:
                    raise ValueError(f"Check non-numeric figure label in {paper} {name}")
            shared = row.get("shared_caption_from")
            if shared:
                owner = records[shared]
                if (owner["page"] != n or not owner.get("caption_bbox") or owner.get("shared_caption_from")
                        or owner["fig_no"] != row["fig_no"] or owner["caption"] != row["caption"]):
                    raise ValueError(f"Invalid shared caption in {paper} {name}")
            entry.update(line=line, caption_line=caption_line,
                         number=row.get("fig_no"), binding=row.get("binding_source"), shared_from=shared,
                         caption_sha256=sha256(row["caption"].encode()).hexdigest() if row.get("caption") else None)
    if len(output) != (_RECONSTRUCTED if reconstructed else _CACHE_COUNTS)[paper]:
        raise ValueError(f"Changed set of cached crops in {paper}")
    return output


def audit(pdf_dir: Path, converted_dir: Path, *, reconstructed: bool = False) -> dict:
    rows = []
    for paper, spec in load_plan(COLLECTIONS["heldout"])["sources"].items():
        original = _pages(pdf_dir / f"{paper}.pdf", spec)
        snapshot(converted_dir / paper, spec)
        rows.extend(_inspect(converted_dir / paper, original, reconstructed=reconstructed))
    omitted = Counter(r["omitted_reason"] for r in rows if not r["retained"])
    expected = Counter(reason for group in _OMIT.values() for reason in group.values())
    if reconstructed:
        # These errors must already be absent in the page cache.
        expected["duplicate"] -= 1
        expected["body"] -= 1
        retired = {("2212.12794", 71, 2), ("1807.06209", 51, 2)}
        if any((r["paper"], r["page"], r["crop"]) in retired for r in rows):
            raise ValueError("Duplicated crop or body mistaken for a figure")
    if omitted != expected:
        raise ValueError("Unexpected set of omitted crops")
    return dict(cached=len(rows), retained=sum(r["retained"] for r in rows), omitted=dict(omitted),
                numbers_checked=sum(r["number_checked"] for r in rows),
                pages_checked=sum(len(pages) for pages in _PRINTED.values()),
                additional_numbers_checked=sum(r["extra_checked"] for r in rows),
                previous_links_checked=sum(r["previously_linked"] for r in rows),
                shared=sum(bool(r.get("shared_from")) for r in rows),
                caption_links=sum(bool(r.get("caption_line")) for r in rows), crops=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--converted-dir", type=Path, required=True)
    parser.add_argument("--reconstructed", action="store_true", help="Check batch 27 crop identities")
    args = parser.parse_args()
    print(json.dumps(audit(args.pdf_dir, args.converted_dir, reconstructed=args.reconstructed), indent=2))
