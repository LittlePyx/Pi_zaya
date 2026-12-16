"""Convert, compare, audit headings or measure page alignment on the fixed offline collection."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import time
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa import audit_default_local_turns as offline
from tools.research_qa.converted_evidence_audit import convert_pdf, split_pages


def _hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _display_math(text: str, number: int) -> list[str]:
    """Keep ordered, separate block hashes so a prose edit cannot mask lost notation."""
    from kb.converter.page_math_boundaries import _delimiter_spans_outside_fences

    spans = _delimiter_spans_outside_fences(text)
    if len(spans) % 2:
        raise ValueError(f"Unpaired display math delimiter on page {number}")
    return [_hash(text[start:end]) for (_, start), (end, _) in zip(spans[::2], spans[1::2])]


def _assets(root: Path, number: int, text: str) -> dict:
    kinds = {"fig": "figures", "table": "table_images", "eq": "equation_images"}
    groups = {name: [] for name in kinds.values()}
    for target in re.findall(r"!\[[^\]]*\]\(([^)]*)\)", text):
        match = re.fullmatch(r"\./assets/(page_(\d+)_(fig|table|eq)_\d+\.png)", target)
        if not match or int(match[2]) != number:
            raise ValueError(f"Unexpected or displaced asset on page {number}")
        path = (root / "assets" / match[1]).resolve(strict=True)
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Asset is outside its conversion directory")
        content = path.read_bytes()
        if not content.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid image on page {number}")
        groups[kinds[match[3]]].append(sha256(content).hexdigest())
    return groups


def snapshot(root: Path, spec: dict) -> dict:
    """Keep hashes and counts only. Missing outputs cannot count as agreement."""
    cache = root / ".conversion_cache"
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["status"] != "ready" or manifest["hits"] or manifest["total_pages"] != spec["pages"]
            or manifest["source_fingerprint"] != spec["sha256"]
            or sorted(manifest["stored"]) != list(range(1, spec["pages"] + 1))):
        raise ValueError("A fresh conversion of every page in the pinned edition is required")
    text = (root / "output.md").read_text(encoding="utf-8")
    pages = {}
    for n, body in enumerate(split_pages(text, spec["pages"]), 1):
        folder = cache / "pages" / f"{n:05d}"
        entry = json.loads((folder / "entry.json").read_text(encoding="utf-8"))
        raw = (folder / "page.txt").read_bytes()
        digest = sha256(raw).hexdigest()
        if (entry["page_number"] != n or entry["status"] != "ready" or entry["markdown_sha256"] != digest
                or any(entry[k] != manifest[k] for k in ("config_fingerprint", "page_output_fingerprint"))):
            raise ValueError(f"Page snapshot is incomplete or stale on page {n}")
        rows = [s for s in body.splitlines() if s.strip().startswith("|") and s.strip().endswith("|")]
        pictures = _assets(root, n, body)
        pages[n] = dict(
            md=_hash(body), raw=digest, tables=_hash("\n".join(rows)), rows=len(rows), **pictures,
            display_math=_display_math(body, n), raw_display_math=_display_math(raw.decode("utf-8"), n),
        )
    return dict(sha256=_hash(text), pages=pages, config=manifest["config_fingerprint"],
                converter=manifest["page_output_fingerprint"])


def compare(a: Path, b: Path, sources: dict) -> dict:
    if a.samefile(b):
        raise ValueError("Use two different directories")
    papers = {}
    totals = Counter()
    for key, spec in sources.items():
        if (a / key).samefile(b / key):
            raise ValueError(f"Both sides point to the same output for {key}")
        left, right = snapshot(a / key, spec), snapshot(b / key, spec)
        changed = {}
        for field in ("md", "raw", "tables", "figures", "table_images", "equation_images", "display_math", "raw_display_math"):
            changed[field] = [n for n, page in left["pages"].items() if page[field] != right["pages"][n][field]]
            totals[field] += len(changed[field])
        same = left["sha256"] == right["sha256"] and not any(changed.values())
        totals["pages"] += len(left["pages"])
        totals["stable_papers"] += int(same)
        papers[key] = dict(same=same, changed=changed, same_converter=left["converter"] == right["converter"],
                           same_config=left["config"] == right["config"], a=left, b=right)
    return dict(papers=papers, totals=dict(totals))


def alignment(pdf_dir: Path, converted_dir: Path, sources: dict) -> dict:
    """Measure only offset inference. The first offset can be the default page origin."""
    from kb.converter.quality_repair import _page_marker_offsets_from_pdf_text
    from tools.research_qa.audit_multi_evidence import _pages

    papers = {}
    for key, spec in sources.items():
        pdf, folder = pdf_dir / f"{key}.pdf", converted_dir / key
        _pages(pdf, spec)
        source = snapshot(folder, spec)
        text = (folder / "output.md").read_text(encoding="utf-8")
        if _hash(text) != source["sha256"]:
            raise ValueError(f"Conversion changed during alignment check for {key}")
        start = time.process_time_ns()
        offsets = _page_marker_offsets_from_pdf_text(text, pdf, snap_to_line_start=False)
        elapsed = time.process_time_ns() - start
        if any(n not in source["pages"] or not 0 <= pos <= len(text) for n, pos in offsets.items()):
            raise ValueError(f"Invalid page or text offset for {key}")
        papers[key] = dict(
            source_sha256=spec["sha256"], md_sha256=source["sha256"], cpu_ms=round(elapsed / 1e6, 3),
            offsets=offsets, missing=sorted(source["pages"].keys() - offsets.keys()),
        )
    return papers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    create = modes.add_parser("convert", help="Retain all eight offline conversions in a new directory")
    create.add_argument("--pdf-dir", type=Path, required=True)
    create.add_argument("--output-dir", type=Path, required=True)
    create.add_argument("--serial", action="store_true")
    check = modes.add_parser("compare", help="Report differences and fail if any output changed")
    check.add_argument("a", type=Path)
    check.add_argument("b", type=Path)
    align = modes.add_parser("align", help="Report character offsets and CPU time in a fresh process")
    align.add_argument("--pdf-dir", type=Path, required=True)
    align.add_argument("--converted-dir", type=Path, required=True)
    headings = modes.add_parser("headings", help="Audit PDF-backed heading demotions on existing conversions")
    headings.add_argument("--pdf-dir", type=Path, required=True)
    headings.add_argument("--converted-dir", type=Path, required=True)
    headings.add_argument("--repair", action="store_true", help="Also exercise the in-memory quality repair path")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="pi-zaya-whole-") as tmp:
        env = offline._environment(Path(tmp).resolve())
        if args.mode == "convert" and args.serial:
            env["KB_PDF_NO_LLM_PAGE_WORKERS"] = "1"
        with patch.dict(os.environ, env, clear=True), offline._local_network(), patch("dotenv.load_dotenv", return_value=False):
            from tools.research_qa.audit_multi_evidence import COLLECTIONS, _pages, load_plan

            sources = load_plan(COLLECTIONS["heldout"])["sources"]
            if args.mode == "convert":
                out = args.output_dir.resolve()
                out.mkdir(parents=True, exist_ok=False)
                for key, spec in sources.items():
                    pdf = args.pdf_dir.resolve() / f"{key}.pdf"
                    _pages(pdf, spec)
                    convert_pdf(pdf, out / key, spec["pages"])
                    print(key, snapshot(out / key, spec)["sha256"], flush=True)
                return 0
            if args.mode == "headings":
                from tools.research_qa.heading_audit import audit

                papers = {}
                for key, spec in sources.items():
                    pdf = args.pdf_dir.resolve() / f"{key}.pdf"
                    _pages(pdf, spec)
                    folder = args.converted_dir.resolve() / key
                    md = folder / "output.md"
                    digest = snapshot(folder, spec)["sha256"]
                    item = audit(md.read_text(encoding="utf8"), pdf, md=md, repair=args.repair)
                    if item["before_sha256"] != digest:
                        raise ValueError(f"Conversion changed during heading check for {key}")
                    papers[key] = item
                print(json.dumps(papers, indent=2))
                return 0
            if args.mode == "align":
                report = alignment(args.pdf_dir.resolve(), args.converted_dir.resolve(), sources)
                print(json.dumps(report, indent=2))
                return 0
            result = compare(args.a, args.b, sources)
            print(json.dumps(result, indent=2))
            return 0 if result["totals"]["stable_papers"] == len(sources) else 1


if __name__ == "__main__":
    raise SystemExit(main())
