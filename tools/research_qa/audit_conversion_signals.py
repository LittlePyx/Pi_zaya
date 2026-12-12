"""Offline controls for merged headers, in-figure text and low-resolution scans.

PDF inputs and optional Tesseract language data stay outside the repository.
No source text, images, user data or credentials appear in the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb.converter.scan_preprocessing import prepare_scan_png, scan_render_dpi
from kb.converter.table_horizontal_headers import horizontal_header_grids
from kb.figure_vector_labels import labels_for_page
from tools.research_qa.audit_multi_evidence import load_plan

_SCAN_SHA = "5b368b416cd283e0995e6385fba3dbc45494585143ffd4a361f05b3e3a06d4ad"
_DPI = 220


def _paper(path: Path, sha: str):
    import fitz

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Unexpected edition of {path.name}")
    return fitz.open(stream=data, filetype="pdf")


def _bert_labels(page) -> dict:
    import fitz

    clip = (71, 58, 531, 221)
    info = {
        "_bbox": (73, 59, 529, 167), "_crop_bbox": clip,
    }
    with TemporaryDirectory(prefix="pi-zaya-figure-") as tmp:
        target = Path(tmp) / "figure.png"
        page.get_pixmap(clip=fitz.Rect(clip), dpi=288).save(target)
        labels = json.loads(labels_for_page(page, info, target) or "[]")
    return {
        "positions": len(labels),
        "expected_labels_present": all(s in {entry[0] for entry in labels} for s in ("Trm", "Lstm", "ELMo")),
        "inside_crop": bool(labels) and all(0 <= n <= 1000 for _, bounds in labels for n in bounds),
    }


def _terms(text: str) -> Counter:
    plain = unicodedata.normalize("NFKC", text).casefold()
    plain = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", plain)
    return Counter(re.findall(r"\b[a-z]{3,}\b|\b\d+(?:\.\d+)?\b", plain))


def _ocr(page, dpi: int, trained: Path, *, enhance: bool) -> Counter:
    import fitz

    png = page.get_pixmap(dpi=dpi, alpha=False).tobytes("png")
    pix = fitz.Pixmap(prepare_scan_png(png) if enhance else png)
    # MuPDF's OCR PDF writer needs RGB without an alpha channel. Normalise
    # the input format for both arms, including the enhanced grayscale PNG.
    if pix.alpha:
        pix = fitz.Pixmap(pix, 0)
    if pix.n != 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    if pix.n != 3 or pix.alpha:
        raise RuntimeError("The OCR control requires RGB with no alpha channel")
    pix.set_dpi(dpi, dpi)
    blob = pix.pdfocr_tobytes(language="eng", tessdata=str(trained))
    with fitz.open(stream=blob, filetype="pdf") as doc:
        # A very faint page may return nothing. Keep that observation in
        # the denominator rather than silently dropping hard examples.
        return _terms(doc[0].get_text())


def _simulate_scan(page, source_dpi: int, trained: Path | None = None, *, fade: float = 0.0) -> dict:
    import fitz

    with fitz.open() as low:
        p = low.new_page(width=page.rect.width, height=page.rect.height)
        p.insert_image(p.rect, pixmap=page.get_pixmap(dpi=source_dpi, colorspace=fitz.csGRAY, alpha=False))
        if fade:
            p.draw_rect(p.rect, color=None, fill=(1, 1, 1), fill_opacity=fade, overlay=True)
        chosen = scan_render_dpi(p, "normal", _DPI)
        result = {"page": page.number + 1, "source_dpi": source_dpi, "enhanced": bool(chosen)}
        if trained:
            reference = _terms(page.get_text())
            before = _ocr(p, _DPI, trained, enhance=False)
            after = _ocr(p, chosen, trained, enhance=True) if chosen else before
            result.update(
                fade=fade, reference=reference.total(),
                before_matches=(reference & before).total(), after_matches=(reference & after).total(),
                before_total=before.total(), after_total=after.total(),
            )
        return result


def _historical(scan_pdf: Path) -> dict:
    with _paper(scan_pdf, _SCAN_SHA) as doc:
        return {
            "pages": len(doc),
            "original_enhanced": sum(bool(scan_render_dpi(pg, "normal", _DPI)) for pg in doc),
            "raster_enhanced": {dpi: sum(_simulate_scan(pg, dpi)["enhanced"] for pg in doc) for dpi in (96, 144, 220)},
        }


def _aggregate(samples: list[dict]) -> dict:
    def total(key: str) -> int:
        return sum(item[key] for item in samples)

    result = {"samples": len(samples), "enhanced": total("enhanced"), "reference": total("reference")}
    for arm in ("before", "after"):
        hits = total(arm + "_matches")
        recognized = total(arm + "_total")
        result[arm] = {
            "matches": hits, "recognized": recognized,
            "empty": sum(item[arm + "_total"] == 0 for item in samples),
            "recall": round(hits / total("reference"), 5),
            "precision": round(hits / recognized, 5) if recognized else None,
        }
    return result


def assess(pdf_dir: Path, scan_pdf: Path | None, tessdata: Path | None, *, fade: float = 0.0) -> dict:
    import fitz

    root = pdf_dir.resolve()
    result = {"pymupdf": fitz.VersionBind, "digital_pages": 0, "digital_enhanced": 0, "horizontal_grids": 0}
    samples = []
    if tessdata:
        tessdata = tessdata.resolve()
        result["eng_sha256"] = hashlib.sha256((tessdata / "eng.traineddata").read_bytes()).hexdigest()
    for paper, spec in load_plan()["sources"].items():
        with _paper(root / f"{paper}.pdf", spec["sha256"]) as doc:
            sampled = False
            for pg in doc:
                result["digital_pages"] += 1
                result["digital_enhanced"] += int(bool(scan_render_dpi(pg, "normal", _DPI)))
                grids = horizontal_header_grids(pg)
                result["horizontal_grids"] += len(grids)
                if paper == "1706.06978" and pg.number == 6:
                    result["din_table_3"] = [
                        {"columns": len(g.columns), "body_rows": len(g.data), "header_depth": g.depth}
                        for g in grids
                    ]
                if paper == "1810.04805" and pg.number == 12:
                    result["bert_figure_3"] = _bert_labels(pg)
                if tessdata and not sampled and _terms(pg.get_text()).total() >= 200:
                    sampled = True
                    for dpi in (96, 144):
                        samples.append({"paper": paper, **_simulate_scan(pg, dpi, tessdata, fade=fade)})
    if scan_pdf:
        result["historical_scan"] = _historical(scan_pdf)
    if tessdata:
        if len(samples) != 2 * len(load_plan()["sources"]):
            raise ValueError("Missing one or more OCR control pages")
        result["ocr"] = samples
        result["ocr_summary"] = {dpi: _aggregate([s for s in samples if s["source_dpi"] == dpi]) for dpi in (96, 144)}
        result["ocr_summary"]["all"] = _aggregate(samples)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--scan-pdf", type=Path, help="Optional 1905 scan from Zenodo record 7113360")
    parser.add_argument("--tessdata", type=Path, help="Optional local Tesseract directory with eng.traineddata")
    parser.add_argument("--fade", type=float, default=0.0, help="Opacity of a white layer for the OCR controls [0,1)")
    args = parser.parse_args()
    if not 0 <= args.fade < 1 or (args.fade and not args.tessdata):
        parser.error("--fade must be in [0,1) and requires --tessdata")
    print(json.dumps(assess(args.pdf_dir, args.scan_pdf, args.tessdata, fade=args.fade), indent=2))


if __name__ == "__main__":
    main()
