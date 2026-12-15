"""Check nine printed lists in eight fixed PDF editions, without sending labels to conversion."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb.reference_index import build_reference_catalog_from_md, parse_reference_line_metadata
from tools.research_qa.audit_multi_evidence import COLLECTIONS, _pages, load_plan
from tools.research_qa.converted_evidence_audit import split_pages

# Physical pages, number of new entries on each, first and last printed identifiers.
# These checks detect missing or merged runs. They are not an accuracy label for every title.
LISTS = {
    "1802.01436": [(12, [16, 12], "Soft-to-Hard Vector Quantization", "Multi-Scale Structural Similarity")],
    "1806.07366": [(10, [13, 20, 20, 8], "Computationally efficient convolved", "Fatode")],
    "1807.06209": [(62, [2, 59, 57, 58, 59, 63, 54, 27], "Astrophysical and Dark Matter", "Transforming gravity")],
    "2001.01568": [(7, [1, 10, 12, 16], "JPEG still picture", "Python Imaging Library")],
    "2009.01075": [(8, [21, 61, 56], "Aasi", "Graham")],
    "2010.08895": [(10, [13, 17, 4], "Solving ill-posed inverse problems", "Bayesian deep convolutional")],
    "2202.11214": [(21, [14, 18, 6], "quiet revolution", "hybrid approach to atmospheric")],
    "2212.12794": [
        (11, [3, 14, 14, 5], "Relational inductive biases", "Improving data-driven global"),
        (99, [12, 16, 14, 7], "Graph element networks", "Graph attention networks"),
    ],
}


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text).casefold() if c.isalnum())


def _inspect_edges(folded: str, pages: list[str], converted: list[str], a: int, b: int) -> str:
    """Classify strict misses separately. Preserve strict scores and never search adjacent unrelated pages."""
    if not 1 <= a <= b <= len(pages) or len(folded) < 12:
        return "unresolved"
    if folded[:16] in pages[a-1] and folded[-16:] in pages[b-1]:
        return ""
    if a == b:
        normalized = pages[a-1].replace("ı", "i")
        if folded[:16] in normalized and folded[-16:] in normalized:
            return "dotless_i"
    if a + 1 == b and folded[:16] in pages[a-1]:
        first = next((line for line in converted[b-1].splitlines() if line.strip()), "")
        fragment = _fold(first)
        if (first.startswith("  ") and 8 <= len(fragment) < 16 and folded.endswith(fragment)
                and fragment in pages[b-1] and folded[:-len(fragment)][-16:] in pages[a-1]):
            return "short_continuation"
    return "unresolved"


def _whole_entry_present(folded: str, pages: list[str], a: int, b: int) -> bool:
    """Require one uninterrupted occurrence, starting and ending on the stated pages."""
    if not folded or not 1 <= a <= b <= len(pages):
        return False
    if a == b:
        return folded in pages[a - 1]
    segment = pages[a - 1:b]
    if not all(segment):
        return False
    joined = "".join(segment)
    # Leave at least one character on the last page. An earlier occurrence
    # entirely on the first page must not mask a later, spanning one.
    last_start = len(joined) - len(segment[-1])
    pos = joined.find(folded, max(0, last_start - len(folded) + 1))
    return 0 <= pos < len(segment[0])


def _measure(section: dict, pages: list[str], converted: list[str], rule: tuple) -> dict:
    start, counts, first, last = rule
    expected = dict(enumerate(counts, start=start))
    rows = section.get("refs") or []
    observed = Counter(int(row.get("page_start") or 0) for row in rows)
    edge_misses, contamination, whole_misses = {}, [], []
    visible_fields = Counter()
    for row in rows:
        raw = row["reference_text"]
        a, b = int(row.get("page_start") or 0), int(row.get("page_end") or 0)
        folded = _fold(re.sub(r"^\[\d+\]\s*", "", raw))
        if reason := _inspect_edges(folded, pages, converted, a, b):
            edge_misses[row["reference_number"]] = reason
        if not _whole_entry_present(folded, pages, a, b):
            whole_misses.append(row["reference_number"])
        if re.search(r"!\[|kb_page:|kb_source_recovery|^#{1,6}\s|\$\$", raw, re.M):
            contamination.append(row["reference_number"])
        parsed = row if row.get("synthetic_reference_number") else parse_reference_line_metadata(raw)
        for key in ("authors", "title", "year"):
            if parsed.get(key) and _fold(str(parsed[key])) in folded:
                visible_fields[key] += 1
    ok = (observed == expected and not contamination and not section.get("missing_numbers")
          and _fold(first) in _fold(rows[0]["reference_text"]) and _fold(last) in _fold(rows[-1]["reference_text"]))
    return dict(physical_start=start, counts=expected, observed=dict(observed), total=len(rows),
                structure_ok=ok, contamination=contamination, edge_misses=edge_misses,
                whole_misses=whole_misses, fields_found_in_entry=dict(visible_fields))


def audit(pdf_dir: Path, converted_dir: Path) -> dict:
    plan = load_plan(COLLECTIONS["heldout"])
    if set(LISTS) != set(plan["sources"]):
        raise ValueError("The PDF panel has changed")
    output = {}
    for key, rules in LISTS.items():
        spec = plan["sources"][key]
        pages = [_fold(p) for p in _pages(pdf_dir / f"{key}.pdf", spec)]
        text = (converted_dir / key / "output.md").read_text(encoding="utf-8")
        converted = split_pages(text, len(pages))
        main = build_reference_catalog_from_md(text)
        groups = [main, *main.get("supplementary_sections", [])]
        if len(groups) != len(rules):
            raise ValueError(f"{key} contains {len(groups)} lists, expected {len(rules)}")
        output[key] = [_measure(g, pages, converted, rule) for g, rule in zip(groups, rules)]
    all_lists = [g for group in output.values() for g in group]
    return dict(papers=output, total=sum(g["total"] for g in all_lists),
                edge_misses=sum(len(g["edge_misses"]) for g in all_lists),
                whole_misses=sum(len(g["whole_misses"]) for g in all_lists),
                unresolved=sum(c == "unresolved" for g in all_lists for c in g["edge_misses"].values()),
                structure_ok=all(g["structure_ok"] for g in all_lists))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", required=True, type=Path, help="Directory containing the heldout PDFs")
    parser.add_argument("--converted-dir", required=True, type=Path, help="Parent of <paper-id>/output.md")
    parser.add_argument("--require-contiguous", action="store_true",
                        help="Also fail if a whole normalized reference is not contiguous on the declared PDF pages")
    args = parser.parse_args()
    result = audit(args.pdf_dir, args.converted_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.require_contiguous and result["whole_misses"]:
        return 1
    return 0 if result["structure_ok"] and not result["unresolved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
