"""Replay the same table pages under serial and concurrent offline conversion."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa import audit_default_local_turns as offline
from tools.research_qa import audit_estimate_table as estimates
from tools.research_qa import audit_interval_table_cells as intervals
from tools.research_qa.audit_multi_evidence import COLLECTIONS, load_plan
from tools.research_qa.audit_ruled_table_cells import _printed_rows, _verify


def check_cells(source: Path, number: int, text: str) -> int:
    import fitz

    with fitz.open(source) as doc:
        page = doc[number-1]
        if source.stem == estimates.PAPER:
            estimates.compare(text, page.get_texttrace())
            return 1
        if source.stem == intervals.PAPER:
            trace = page.get_texttrace()
            count = 0
            for label, (physical, *_) in intervals.CELLS.items():
                if physical == number:
                    intervals.compare(label, text, trace)
                    count += 1
            return count
        # Separate fixed box for the right-column table with an empty stub.
        original = _printed_rows(page, (308, 562.4, 510, 617.7))
        _verify(text, original, number)
        return 1


def _convert(source: Path, page: int, out: Path) -> dict:
    from kb.converter.config import ConvertConfig
    from kb.converter.pipeline import PDFConverter

    start = time.perf_counter()
    result = {"paper": source.stem, "page": page, "valid": False}
    try:
        options = ConvertConfig(
            pdf_path=source, out_dir=out, start_page=page-1, end_page=page,
            translate_zh=False, skip_existing=False, keep_debug=False, llm=None, speed_mode="no_llm",
        )
        PDFConverter(options).convert(str(source), str(out))
        text = (out / "output.md").read_text(encoding="utf-8")
        images = re.findall(r"!\[[^\]]*\]\(\./assets/(page_\d+_table_\d+\.png)\)", text)
        figures = re.findall(r"!\[[^\]]*\]\(\./assets/(page_\d+_fig_\d+\.png)\)", text)
        result.update(markdown_sha256=sha256(text.encode()).hexdigest(), chars=len(text),
                      rows=sum(s.startswith("|") for s in text.splitlines()),
                      figures=[sha256((out / "assets" / name).read_bytes()).hexdigest() for name in figures],
                      images=[sha256((out / "assets" / name).read_bytes()).hexdigest() for name in images])
        if re.findall(r"<!-- kb_page: (\d+) -->", text) != [str(page)]:
            raise ValueError("Page marker mismatch")
        result.update(tables=check_cells(source, page, text), valid=True)
    except Exception as exc:
        # Keep failures in the denominator and never emit local paths or paper passages.
        result["error"] = type(exc).__name__
        print(f"{source.stem} page {page} failed: {exc}", file=sys.stderr)
    result["seconds"] = round(time.perf_counter() - start, 3)
    return result


def audit(root: Path, folder: Path, workers: int) -> dict:
    sources = load_plan(COLLECTIONS["heldout"])["sources"]
    papers = {"1806.07366": [3], intervals.PAPER: sorted({v[0] for v in intervals.CELLS.values()}),
              estimates.PAPER: [estimates.PAGE]}
    tasks = []
    for paper, numbers in papers.items():
        source = folder / (paper + ".pdf")
        if sha256(source.read_bytes()).hexdigest() != sources[paper]["sha256"]:
            raise ValueError(f"Edition mismatch for {paper}")
        tasks.extend((source, number) for number in numbers)
    rows = []
    with redirect_stdout(sys.stderr):
        for batch, jobs in (("serial", 1), ("parallel", workers), ("repeat", workers)):
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                futures = [pool.submit(_convert, path, number, root / batch / f"{path.stem}-{number}")
                           for path, number in tasks]
                for future in futures:
                    rows.append({"batch": batch, **future.result()})
    distinct = {}
    artwork = {}
    for row in rows:
        key = (row["paper"], row["page"])
        artwork.setdefault(key, set()).add(tuple(row.get("figures", ())))
        distinct.setdefault(key, set()).add((row.get("markdown_sha256"), tuple(row.get("images", ()))))
    stable = {key for key, values in distinct.items() if len(values) == 1 and all(h for h, _ in values)}
    return dict(workers=workers, pages=len(tasks), valid=sum(r["valid"] for r in rows),
                stable_with_figures=sum(len(artwork[key]) == 1 for key in stable),
                stable=len(stable), runs=rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(2, 8), default=6)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="pi-zaya-table-") as name:
        root = Path(name).resolve()
        with patch.dict(os.environ, offline._environment(root), clear=True), offline._local_network():
            with patch("dotenv.load_dotenv", return_value=False):
                result = audit(root, args.pdf_dir.resolve(strict=True), args.workers)
    print(json.dumps(result, indent=2))
    complete = result["valid"] == len(result["runs"])
    consistent = result["pages"] == result["stable"] == result["stable_with_figures"]
    return 0 if complete and consistent else 1


if __name__ == "__main__":
    raise SystemExit(main())
