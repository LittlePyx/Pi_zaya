"""Offline whole-paper conversion, preserving the product's original page and chunk boundaries."""

from __future__ import annotations

import re
import shutil
import sys
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path


def split_pages(text: str, expected: int) -> list[str]:
    pieces = re.split(r"<!--\s*kb_page:\s*(\d+)\s*-->", text, flags=re.I)
    if list(map(int, pieces[1::2])) != list(range(1, expected + 1)):
        raise ValueError("Missing, out-of-order or repeated physical page marker")
    return pieces[2::2]


def convert_pdf(pdf: Path, output: Path, expected: int) -> tuple[str, list[str]]:
    from kb.converter.config import ConvertConfig
    from kb.converter.pipeline import PDFConverter

    config = ConvertConfig(
        pdf_path=pdf, out_dir=output, translate_zh=False, start_page=0, end_page=-1,
        skip_existing=False, keep_debug=False, llm=None, speed_mode="no_llm",
    )
    with redirect_stdout(sys.stderr):
        PDFConverter(config).convert(str(pdf), str(output))
    text = (output / "output.md").read_text(encoding="utf-8")
    return text, split_pages(text, expected)


def assess_source(key: str, pages: list[str], chunks: list[dict], cases: list[dict]) -> dict:
    """Separate a page match from a same-chunk match, without putting target terms into the index."""
    from tools.research_qa.audit_multi_evidence import covers

    on_page, in_chunk = [], []
    for case in cases:
        for i, group in enumerate(case["groups"], 1):
            if group["paper"] != key:
                continue
            label = f"{case['id']}.{i}"
            page = group["page"]
            meta = {"source_path": key + ".md", "page_start": page}
            if covers({"text": pages[page - 1], "meta": meta}, group):
                on_page.append(label)
            if any(covers(hit, group) for hit in chunks):
                in_chunk.append(label)
    return {"pages": len(pages), "chunks": len(chunks), "on_page": on_page, "in_chunk": in_chunk}


def prepare_converted_document(
    source: Path, path: Path, output: Path, expected: int, cases: list[dict], *, reuse: dict | None = None,
) -> tuple[list[dict], dict]:
    from kb.chunking import chunk_markdown

    key = path.stem
    signature = {}
    if reuse is None:
        text, pages = convert_pdf(source, output, expected)
    else:
        from tools.research_qa.audit_converted_outputs import snapshot

        if sha256(source.read_bytes()).hexdigest() != reuse["sha256"] or expected != reuse["pages"]:
            raise ValueError("Unexpected PDF edition or page count")
        verified = snapshot(output, reuse)
        signature = {k: verified[k] for k in ("config", "converter", "sha256")}
        text = (output / "output.md").read_text(encoding="utf-8")
        if sha256(text.encode()).hexdigest() != signature["sha256"]:
            raise ValueError("The inspected conversion changed before indexing")
        pages = split_pages(text, expected)
    path.parent.mkdir(parents=True, exist_ok=False)
    # Keep each paper's assets beside its Markdown without sharing an assets
    # directory. Do not inject anchors, split by page, or override page metadata.
    path.write_text(text, encoding="utf-8")
    if (output / "assets").is_dir():
        shutil.copytree(output / "assets", path.parent / "assets")
    chunks = chunk_markdown(text, path.name)
    for i, hit in enumerate(chunks):
        hit["id"] = hit["meta"]["chunk_id"] = f"{key}:{i}"
    return chunks, {**assess_source(key, pages, chunks, cases), **signature}
