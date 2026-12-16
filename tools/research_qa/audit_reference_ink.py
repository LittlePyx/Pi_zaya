"""Independent, punctuation-sensitive PDF checks for strict catalog misses.

Retain the original contiguous and edge metrics. No converter repair or
reference normalization may supply text to the printed side of this check.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa import audit_reference_catalogs as catalogs
from tools.research_qa.printed_script_audit import printed_operators

_MARKS = {"´": "\u0301", "¨": "\u0308", "ˇ": "\u030c", "˜": "\u0303"}


@dataclass(frozen=True)
class Line:
    page: int
    box: tuple[float, float, float, float]
    text: str
    accents: int = 0


def _compact(text: str) -> str:
    return "".join(unicodedata.normalize("NFC", text).split())


def _accent(first: dict, second: dict) -> str:
    """Only a mark superimposed on its own base can change a letter."""
    if first["c"] not in _MARKS or not second["c"].isalpha():
        return ""
    a, b = first["bbox"], second["bbox"]
    w, h = b[2] - b[0], b[3] - b[1]
    if (w <= 0 or h <= 0 or abs(a[0] + a[2] - b[0] - b[2]) > w * 0.5
            or abs(a[3] - b[3]) > h * 0.15 or abs(a[1] - b[1]) > h * 0.15):
        return ""
    value = unicodedata.normalize("NFC", second["c"].replace("ı", "i") + _MARKS[first["c"]])
    return value if len(value) == 1 else ""


def _printed_line(page: int, row: dict) -> Line:
    chars = [c for s in row["spans"] for c in s["chars"]]
    parts = []
    i = accents = 0
    while i < len(chars):
        if i + 1 < len(chars) and (value := _accent(chars[i], chars[i + 1])):
            parts.append(value)
            accents += 1
            i += 2
        else:
            parts.append(chars[i]["c"])
            i += 1
    return Line(page, tuple(row["bbox"]), _compact("".join(parts)), accents)


def _page(page) -> list[Line]:
    import fitz

    raw = page.get_text("rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)
    result = []
    for block in raw["blocks"]:
        for row in block.get("lines", []):
            line = _printed_line(page.number + 1, printed_operators(page, row))
            if not line.text:
                continue
            if result:
                last = result[-1]
                a, b = last.box, line.box
                # A justified bibliography row can arrive as one line per
                # word. Do not sort by y, which would interleave columns.
                if abs(b[1] - a[1]) < 0.5 and 0 <= b[0] - a[2] < 1.8 * (a[3] - a[1]):
                    result[-1] = Line(last.page, (a[0], a[1], b[2], max(a[3], b[3])),
                                      last.text + line.text, last.accents + line.accents)
                    continue
            result.append(line)
    return result


def _across(first: list[Line], last: list[Line], heights: tuple[float, float]) -> list[Line]:
    """Omit exactly one folio and one repeated running head at the physical break."""
    if min(len(first), len(last)) < 3 or last[0].page != first[0].page + 1:
        return []
    a, b, number = first[0], last[0], first[-1]
    if (len(a.text) < 8 or a.text != b.text or a.box[3] > heights[0] * 0.08 or b.box[3] > heights[1] * 0.08
            or max(abs(x - y) for x, y in zip(a.box, b.box)) > 1.0
            or number.text != str(first[0].page) or number.box[1] < heights[0] * 0.92):
        return []
    return first[:-1] + last[1:]


def _wrapped(line: Line, after: Line, lines: list[Line]) -> bool:
    if (line.page != after.page or not re.search(r"[a-zA-Z]{2}-$", line.text)
            or not re.match("[a-z]{2}", after.text)):
        return False
    a, b = line.box, after.box
    height = a[3] - a[1]
    return (0.6 * height < b[1] - a[1] < 1.8 * height and abs(a[0] - b[0]) <= 2 * height
            and sum(other.page == line.page and abs(other.box[2] - a[2]) < 2 for other in lines) >= 3)


def _proof(text: str, lines: list[Line], first: int, last: int) -> dict | None:
    """Require a unique run of complete physical lines, with both endpoints on record."""
    expected = _compact(text)
    if len(expected) < 24 or last not in (first, first + 1):
        return None
    matches = []
    for start, row in enumerate(lines):
        if row.page != first or not expected.startswith(row.text.rstrip("-")):
            continue
        pos = repaired = 0
        for j in range(start, len(lines)):
            line = lines[j]
            if not line.text or not first <= line.page <= last:
                break
            if expected.startswith(line.text, pos):
                pos += len(line.text)
            elif (j + 1 < len(lines) and _wrapped(line, lines[j + 1], lines)
                  and pos + len(line.text) - 1 < len(expected) and expected.startswith(line.text[:-1], pos)):
                pos += len(line.text) - 1
                repaired += 1
            else:
                break
            if pos != len(expected):
                continue
            if line.page == last:
                group = lines[start:j + 1]
                matches.append(dict(
                    pages=[first, last], chars=pos, accents=sum(item.accents for item in group),
                    line_hyphens=repaired, boxes=[[item.page, *(round(x, 2) for x in item.box)] for item in group],
                    text_sha256=hashlib.sha256(expected.encode()).hexdigest(),
                ))
            break
    return matches[0] if len(matches) == 1 else None


def _check(doc, misses: list[dict]) -> list[dict]:
    cache = {}
    result = []
    for row in misses:
        a, b = row["page_start"], row["page_end"]
        lines = []
        if 1 <= a <= b <= len(doc) and b - a <= 1:
            for page in (a, b):
                if page not in cache:
                    cache[page] = _page(doc[page - 1])
            lines = cache[a] if a == b else _across(cache[a], cache[b], (doc[a - 1].rect.height, doc[b - 1].rect.height))
        raw = row["reference_text"]
        proof = _proof(raw, lines, a, b)
        # Controls change an accent or a digit, and the first punctuation.
        accented = next((c for c in raw if any(unicodedata.combining(x)
                                               for x in unicodedata.normalize("NFD", c))), "")
        variants = [re.sub(r"\d", lambda m: str((int(m[0]) + 1) % 10), raw, count=1),
                    re.sub("[.,]", "!", raw, count=1)]
        if "=" in raw:
            variants.append(raw.replace("=", "¼", 1))
            variants.append(raw.replace("/", "=", 1))
        if accented:
            variants.append(raw.replace(accented, unicodedata.normalize("NFD", accented)[0], 1))
        variants = [s for s in variants if s != raw]
        rejected = sum(_proof(s, lines, a, b) is None for s in variants)
        result.append(dict(number=row["reference_number"], verified=bool(proof), proof=proof,
                           mutations=len(variants), rejected=rejected))
    return result


def audit(pdf_dir: Path, converted_dir: Path) -> dict:
    import fitz

    strict = catalogs.audit(pdf_dir, converted_dir)
    plan = catalogs.load_plan(catalogs.COLLECTIONS["heldout"])
    checks = []
    for key, series in strict["papers"].items():
        if not any(group["whole_misses"] for group in series):
            continue
        data = (pdf_dir / f"{key}.pdf").read_bytes()
        if hashlib.sha256(data).hexdigest() != plan["sources"][key]["sha256"]:
            raise ValueError("Changed PDF edition")
        catalog = catalogs.build_reference_catalog_from_md((converted_dir / key / "output.md").read_text(encoding="utf-8"))
        groups = [catalog, *catalog.get("supplementary_sections", [])]
        with fitz.open(stream=data, filetype="pdf") as doc:
            for group, record in zip(groups, series, strict=True):
                misses = [r for r in group["refs"] if r["reference_number"] in record["whole_misses"]]
                checks.extend(dict(paper=key, section=record["physical_start"], **r) for r in _check(doc, misses))
    ok = (strict["structure_ok"] and len(checks) == strict["whole_misses"]
          and all(r["verified"] and r["mutations"] == r["rejected"] for r in checks))
    return dict(total=strict["total"], strict_edge_misses=strict["edge_misses"], strict_whole_misses=strict["whole_misses"],
                layout_verified=sum(r["verified"] for r in checks), checks=checks, ok=ok)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", required=True, type=Path)
    parser.add_argument("--converted-dir", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.pdf_dir, args.converted_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
