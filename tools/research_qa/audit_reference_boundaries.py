"""Measure local page conversion on both sides of a bibliography heading.

This checks retention of distinctive text sequences. It does not judge whether
a reference was parsed, identified or cited correctly. No library is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa import audit_default_local_turns as offline

_HEADING = re.compile(r"(?im)^\s*(?:references|bibliography|references and notes|literature cited)\s*$")


def _windows(text: str) -> set[tuple[str, ...]]:
    folded = unicodedata.normalize("NFKC", text).casefold()
    folded = re.sub(r"(?<=\w)-\s*\n(?=\w)", "", folded)
    tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?|[\u4e00-\u9fff]", folded)
    return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))


def measure(raw: str, converted: str, number: int) -> dict:
    if re.findall(r"<!-- kb_page: (\d+) -->", converted) != [str(number)]:
        raise ValueError(f"Single-page conversion lost or duplicated marker {number}")
    before, after = _HEADING.split(raw, maxsplit=1)
    left, right = _windows(before), _windows(after)
    seen = _windows(converted.replace(f"<!-- kb_page: {number} -->", ""))
    # Exclude windows shared across the heading. A repeated header or name
    # on the other side must not stand in for a missing source passage.
    return {
        "page": number, "prefix_chars": len(before.strip()),
        "before": len(left - right), "kept_before": len((left - right) & seen),
        "after": len(right - left), "kept_after": len((right - left) & seen),
    }


def audit(root: Path, pdf_dir: Path) -> dict:
    import fitz

    from kb.converter.config import ConvertConfig
    from kb.converter.pipeline import PDFConverter

    plan, folders = offline._fixture("mixed")
    pages = {}
    for paper, spec in sorted(plan["sources"].items()):
        source = pdf_dir / folders[paper] / f"{paper}.pdf"
        if hashlib.sha256(source.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"PDF edition changed for {paper}")
        with fitz.open(source) as doc:
            if len(doc) != spec["pages"]:
                raise ValueError(f"PDF page count changed for {paper}")
            selected = [(page.number, text) for page in doc if _HEADING.search(text := page.get_text())]
        for index, raw in selected:
            key = f"{paper}-{index + 1}"
            out = root / key
            config = ConvertConfig(
                pdf_path=source, out_dir=out, translate_zh=False, start_page=index, end_page=index + 1,
                skip_existing=False, keep_debug=False, llm=None, speed_mode="no_llm",
            )
            with redirect_stdout(sys.stderr):
                PDFConverter(config).convert(str(source), str(out))
            text = (out / "output.md").read_text(encoding="utf-8")
            pages[key] = {"paper": paper, **measure(raw, text, index + 1)}
    if len(pages) != 20:
        raise ValueError("The frozen 25-paper library should contain 20 candidate pages")
    return pages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", required=True, type=Path, help="Root of the frozen mixed PDF collection")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="pi-zaya-ref-pages-") as name:
        root = Path(name).resolve()
        with patch.dict(os.environ, offline._environment(root), clear=True), offline._local_network():
            with patch("dotenv.load_dotenv", return_value=False):
                result = audit(root, args.pdf_dir.resolve(strict=True))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
