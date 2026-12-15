"""Verify changed control characters against embedded Type 1 encoding declarations.

The product uses glyph indices and origins. Here the oracle reads the pinned
fonts' literal code-to-name entries, without loading or executing a font program.
Only hashes and counts leave this development control.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa.audit_converted_outputs import _display_math, snapshot
from tools.research_qa.audit_multi_evidence import COLLECTIONS, load_plan
from tools.research_qa.converted_evidence_audit import split_pages

_CONTROLS = re.compile(r"[\x00-\x08\x0e-\x1b]")
_VALUES = {"parenleft": "(", "parenright": ")", "bracketleft": "[", "bracketright": "]",
           "braceleft": r"\{", "braceright": r"\}"}


def _declared(program: bytes) -> dict[int, str]:
    # Parse data only. Ignore comments, encrypted commands and ambiguous entries.
    prefix = program[:65536].split(b"eexec", 1)[0].split(b"/Encoding 256 array")
    if len(prefix) != 2 or b"readonly def" not in prefix[1]:
        return {}
    names = defaultdict(list)
    for line in prefix[1].split(b"readonly def", 1)[0].splitlines():
        match = re.fullmatch(rb"dup\s+([0-9]{1,3})\s+/([a-zA-Z0-9]+)\s+put", line.strip())
        if match:
            key = re.sub(r"(?:big|Big)g?$", "", match[2].decode("ascii"))
            names[int(match[1])].append(_VALUES.get(key, ""))
    return {code: v[0] for code, v in names.items() if len(v) == 1 and v[0]}


def _printed(page) -> dict[str, list[str]]:
    import fitz

    fonts = defaultdict(dict)
    for xref, fmt, kind, name, _, encoding, *_ in page.get_fonts():
        face = re.sub(r"^[A-Z]{6}\+", "", name)
        fonts[face][xref] = (
            _declared(page.parent.extract_font(xref)[-1])
            if xref > 0 and fmt == "pfa" and kind == "Type1" and not encoding else {}
        )
    result = defaultdict(list)
    text = page.get_text("dict", flags=fitz.TEXT_CID_FOR_UNKNOWN_UNICODE)
    for block in text["blocks"]:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                sources = fonts[span["font"]]
                names = next(iter(sources.values())) if len(sources) == 1 else {}
                for c in _CONTROLS.findall(span["text"]):
                    result[c].append(names.get(ord(c), ""))
    return result


def compare(before: str, after: str, printed: dict[str, list[str]], number: int) -> dict:
    counts = Counter(_CONTROLS.findall(before))
    expected = before
    known = 0
    for c, n in counts.items():
        labels = printed.get(c, [])
        if not labels:
            raise ValueError(f"Page {number} has controls without printed counterparts")
        if len(labels) >= n and len(set(labels)) == 1 and labels[0]:
            known += n
            expected = expected.replace(c, labels[0])
        else:
            expected = expected.replace(c, chr(0x2400 + ord(c)))
    if _CONTROLS.search(after):
        raise ValueError(f"Control codes remain on page {number}")
    if re.findall(r"[\u2400-\u241b]", expected) != re.findall(r"[\u2400-\u241b]", after):
        raise ValueError(f"Incorrect count or identity of unknown symbols on page {number}")
    # Compare every affected line in order, allowing other lines to have
    # independent inline typography improvements. Check all display math.
    affected = [e for line, e in zip(before.split("\n"), expected.split("\n")) if _CONTROLS.search(line)]
    seen = iter(after.split("\n"))
    if not all(any(line == expected_line for line in seen) for expected_line in affected):
        raise ValueError(f"Character or context changed on page {number}")
    original = _display_math(before, number)
    final = _display_math(after, number)
    if len(original) != len(final) or _display_math(expected, number) != final:
        raise ValueError(f"Unexpected formula change on page {number}")
    return dict(page=number, controls=sum(counts.values()), verified=known, unresolved=sum(counts.values())-known,
                lines=len(affected), display_blocks=len(original), edited_blocks=sum(a != b for a, b in zip(original, final)),
                context_sha256=sha256("\n".join(affected).encode()).hexdigest())


def audit(pdf_dir: Path, before: Path, after: Path) -> dict:
    import fitz

    rows = []
    for key, spec in load_plan(COLLECTIONS["heldout"])["sources"].items():
        pdf = pdf_dir / (key + ".pdf")
        if sha256(pdf.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError("Source edition mismatch")
        pages = []
        for root in (before, after):
            snapshot(root / key, spec)
            pages.append(split_pages((root / key / "output.md").read_text(encoding="utf8"), spec["pages"]))
        with fitz.open(pdf) as doc:
            if len(doc) != spec["pages"]:
                raise ValueError("Physical page count mismatch")
            for i, (a, b) in enumerate(zip(*pages), 1):
                printed = _printed(doc[i-1]) if _CONTROLS.search(a) else {}
                rows.append(dict(paper=key, **compare(a, b, printed, i)))
    totals = {name: sum(row[name] for row in rows)
              for name in ("controls", "verified", "unresolved", "lines", "display_blocks", "edited_blocks")}
    if not totals["controls"]:
        raise ValueError("The input must include the pre-repair controls")
    return dict(pages=rows, totals=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.pdf_dir, args.before, args.after), indent=2))
