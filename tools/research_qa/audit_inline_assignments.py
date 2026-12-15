"""Isolate printed inline assignments and reclassified prose in two fresh conversions.

Check raw and assembled pages independently. Require every new script's exact
printed context and baseline. Only unwrap a display if its whole contents
reappear in order both in the PDF and around a verified inline assignment.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa.audit_converted_outputs import _display_math, compare
from tools.research_qa.audit_multi_evidence import COLLECTIONS, load_plan
from tools.research_qa.audit_pdf_glyphs import _SCRIPT
from tools.research_qa.converted_evidence_audit import split_pages


def _compact(text: str) -> str:
    return "".join(text.split())


def _printed(text: str) -> str:
    return _compact(unicodedata.normalize("NFKC", text))


def _ink(page) -> tuple[str, list[tuple[float, float]]]:
    import fitz

    letters, positions = [], []
    blocks = page.get_text("rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)["blocks"]
    for block in blocks:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                for char in span["chars"]:
                    value = _printed(char["c"])
                    letters.append(value)
                    positions.extend([(char["origin"][1], span["size"])] * len(value))
    return "".join(letters), positions


def _plain(text: str) -> str:
    return _SCRIPT.sub(lambda m: "".join(m.groups("")), text)


def _scripts(after: str, ink: str, positions: list) -> tuple[list[int], int, int]:
    starts = []
    powers = glyphs = 0
    for match in _SCRIPT.finditer(after):
        base, suffix = (match[1], match[2]) if match[1] else (match[3], match[4])
        prefix = _printed(_plain(after[:match.start()]))
        left = prefix[-17:]
        right = _printed(_plain(after[match.end():]))[:17]
        context = left + base + suffix + right
        at = ink.find(context)
        if len(left + right) < 20 or at < 0 or ink.find(context, at + 1) >= 0:
            raise ValueError("No unique printed context for an assignment")
        start = at + len(left)
        y, size = positions[start]
        for j in range(len(base) + len(suffix)):
            baseline, height = positions[start + j]
            if j < len(base):
                if abs(y - baseline) > .1 * size:
                    raise ValueError("Split base")
                continue
            shift = (y - baseline) * (1 if match[1] else -1)
            if not (0 < height < .9 * size and .1 * size <= shift <= .8 * size):
                raise ValueError("Incorrect baseline or glyph size")
            glyphs += 1
        powers += bool(match[1])
        starts.append(len(prefix))
    return starts, powers, glyphs


def check_page(before: str, after: str, ink: str, positions: list, page: int) -> dict:
    starts, powers, glyphs = _scripts(after, ink, positions)
    if not starts or _SCRIPT.search(before):
        raise ValueError("Expected an isolated introduction of simple scripts")
    previous, current = _display_math(before, page), _display_math(after, page)
    bodies = before.split("$$")[1::2]
    if len(bodies) != len(previous):
        raise ValueError("Ambiguous display delimiters")
    original = before
    plain = _plain(after)
    visible = _printed(plain)
    kept = 0
    for digest, body in zip(previous, bodies):
        if kept < len(current) and current[kept] == digest:
            kept += 1
            continue
        phrase = _printed(body)
        offset = visible.find(phrase)
        if ("=" not in body or len(re.findall(r"[A-Za-z]{3,}", body)) < 5
                or ink.count(phrase) != 1 or visible.count(phrase) != 1
                or not any(offset <= start < offset + len(phrase) for start in starts)):
            raise ValueError("Removed display is not a complete printed passage with a verified assignment")
        original = original.replace("$$" + body + "$$", body, 1)
    if kept != len(current) or _compact(original) != _compact(plain):
        raise ValueError("Unexpected text, punctuation, order or display changes")
    return dict(page=page, before_sha256=sha256(before.encode()).hexdigest(),
                after_sha256=sha256(after.encode()).hexdigest(), raised=powers, lowered=len(starts) - powers,
                script_glyphs=glyphs, retained_displays=kept, unwrapped_displays=len(previous) - kept)


def audit(pdf_dir: Path, before: Path, after: Path) -> list[dict]:
    import fitz

    sources = load_plan(COLLECTIONS["heldout"])["sources"]
    results = compare(before, after, sources)
    rows = []
    for key, entry in results["papers"].items():
        pdf = pdf_dir / (key + ".pdf")
        spec = sources[key]
        changes = entry["changed"]
        if (not entry["same_config"] or sha256(pdf.read_bytes()).hexdigest() != spec["sha256"]
                or any(changes[k] for k in ("figures", "tables", "table_images"))):
            raise ValueError("Source, configuration or table/figure changes outside the assignment check")
        with fitz.open(pdf) as doc:
            if len(doc) != spec["pages"]:
                raise ValueError("Physical page count mismatch")
            roots = [d / key for d in (before, after)]
            pages = [split_pages((d / "output.md").read_text(encoding="utf8"), len(doc)) for d in roots]
            for n in sorted(set(changes["md"] + changes["raw"])):
                ink, positions = _ink(doc[n - 1])
                for kind in ("md", "raw"):
                    if n not in changes[kind]:
                        continue
                    if kind == "md":
                        a, b = (p[n - 1] for p in pages)
                    else:
                        a, b = ((d / ".conversion_cache/pages" / f"{n:05d}" / "page.txt").read_text(encoding="utf8")
                                for d in roots)
                    rows.append(dict(paper=key, stage=kind, **check_page(a, b, ink, positions, n)))
    if not rows:
        raise ValueError("No changed pages")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.pdf_dir, args.before, args.after), indent=2))
