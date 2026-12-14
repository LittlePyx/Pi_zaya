"""Reproduce one public, duplicate-label table lookup and both real reader journeys.

By default, isolate the table extractor on the frozen PDF text layer.
With --full-conversion, index the local converter's entire unedited output
and verify the physical page, original cells and exception in the discussion.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa import audit_default_local_turns as offline


def _fixture(pdf: Path, *, convert_into: Path | None = None) -> str:
    import fitz

    from kb.converter.tables import _extract_tables_by_layout
    from tools.research_qa import audit_multi_evidence as qa

    pages = qa._pages(pdf, offline._fixture("reading")[0]["sources"]["1706.03762"])
    with fitz.open(pdf) as doc:
        (_, grid), = _extract_tables_by_layout(doc[9], pdf_path=pdf, page_index=9, use_pdfplumber_fallback=True)
    blocks = pages[9].split("\n\n")
    # Confirm the converter preserved all cell text in PDF reading order.
    flat = " ".join(v.strip() for i, line in enumerate(grid.splitlines()) if i != 1
                    for v in line.strip().strip("|").split("|"))
    if " ".join(flat.split()) != blocks[1]:
        raise ValueError("Extracted cells differ from the page text")
    if convert_into is not None:
        from kb.converter.config import ConvertConfig
        from kb.converter.pipeline import PDFConverter

        config = ConvertConfig(
            pdf_path=pdf, out_dir=convert_into, translate_zh=False, start_page=0, end_page=-1,
            skip_existing=False, keep_debug=False, llm=None, speed_mode="no_llm",
        )
        with redirect_stdout(sys.stderr):
            PDFConverter(config).convert(str(pdf), str(convert_into))
        text = (convert_into / "output.md").read_text(encoding="utf-8")
        pieces = re.split(r"<!-- kb_page: (\d+) -->", text)
        if list(map(int, pieces[1::2])) != list(range(1, len(pages) + 1)):
            raise ValueError("Missing, out-of-order or repeated physical page marker")
        converted = pieces[2::2]
        if grid.strip() not in converted[9] or any(
            "WSJ 23 F1" in body or "Transformer (4 layers)" in body for i, body in enumerate(converted) if i != 9
        ):
            raise ValueError("The physical table moved, changed cells or leaked onto a different page")
        if not re.search(r"with the exception of[\s\S]+?^#+ References\s*$", converted[9], re.M):
            raise ValueError("Results and references must survive together on page 10")
        return text
    blocks[1] = grid.strip()
    pages[9] = "\n\n".join(blocks)
    return "\n\n".join(f"<!-- kb_page: {i} -->\n\n{text}" for i, text in enumerate(pages, 1))


def _audit(root: Path, source: Path, *, full_conversion: bool = False) -> dict:
    from fastapi.testclient import TestClient

    from api.main import app
    from api.routers import chat as router
    from kb.chunking import chunk_markdown
    from kb.store import save_docs_index, write_doc_chunks
    from tools.research_qa.local_reader_audit import reader_session

    db, md, pdf = root / "db", root / "markdown" / "1706.03762.md", root / "pdfs" / "1706.03762.pdf"
    if router.get_settings().db_dir != db or router.get_settings().chat_db_path != root / "chat.sqlite3":
        raise ValueError("Expected the temporary profile")
    for folder in (db, md.parent, pdf.parent):
        folder.mkdir(exist_ok=True)
    output = root / "converted" if full_conversion else None
    content = _fixture(source, convert_into=output)
    if output and (output / "assets").is_dir():
        shutil.copytree(output / "assets", md.parent / "assets")
    md.write_text(content, encoding="utf-8")
    shutil.copyfile(source, pdf)
    rows = chunk_markdown(content, str(md))
    for i, row in enumerate(rows):
        row["id"] = row["meta"]["chunk_id"] = f"paper:{i}"
    write_doc_chunks(db, "paper", rows)
    save_docs_index(db, {"paper": {"path": str(md), "num_chunks": len(rows), "index_status": "ready"}})
    prompt = ("What WSJ 23 F1 does Table 4 give for Transformer (4 layers) in semi-supervised training? "
              "What does the text say?")
    client = TestClient(app)
    try:
        conv, _, hits = offline._ask(client, router, "table", {
            "prompt": prompt, "query_scope": "current_paper", "source_lock_path": str(md),
        }, {str(md)}, 6)
        url = f"/api/conversations/{conv}/messages_page"
        reply = client.get(url, params={"limit": 1, "render_packet_only": 1}).json()["messages"][-1]
        table, = reply["meta"]["local_evidence_tables"]
        if (table["headers"] != ["Parser", "Training", "WSJ 23 F1"]
                or table["values"] != ["Transformer (4 layers)", "semi-supervised", "92.7"]
                or not table["prose_anchor"] or table["check_columns"]):
            raise ValueError("The condition, table or prose binding changed")
        packet = reply["meta"]["paper_guide_contracts"]["render_packet"]
        by_id = {c["anchor"]: c for c in packet["cite_details"]}
        if (by_id[table["anchor"]]["page_start"] != 10 or by_id[table["prose_anchor"]]["page_start"] != 10
                or "with the exception of" not in by_id[table["prose_anchor"]]["reader_evidence_quote"]):
            raise ValueError("Wrong physical page or missing qualification")
        with reader_session(root) as reader:
            return reader(conv, hits, table=True)
    finally:
        client.close()
        router.get_chat_store.cache_clear()
        router.get_settings.cache_clear()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Frozen 1706.03762.pdf from the reading collection")
    parser.add_argument("--full-conversion", action="store_true", help="Run the local no-LLM converter on all pages")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="pi-zaya-table-") as name:
        root = Path(name).resolve()
        with patch.dict(os.environ, offline._environment(root), clear=True), offline._local_network():
            with patch("dotenv.load_dotenv", return_value=False):
                result = _audit(root, args.pdf.resolve(strict=True), full_conversion=args.full_conversion)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
