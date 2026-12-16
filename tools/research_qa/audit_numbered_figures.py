"""Ask about each printed figure in a verified conversion of the eight heldout PDFs.

A match requires the right paper, physical page, complete label and the
caption prefix taken from the PDF, without using the image or heading text
as a substitute. This checks navigation, not interpretation of a diagram.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.research_qa import audit_default_local_turns as offline
from tools.research_qa import audit_figure_layouts as layouts
from tools.research_qa import audit_multi_evidence as qa
from tools.research_qa.converted_evidence_audit import prepare_converted_document
from tools.research_qa.offline_turn_audit import visible_groups


def _prepare(root, pdf_dir, converted):
    db = root/"db"
    db.mkdir()
    manifest, labels, versions = {}, defaultdict(dict), set()
    plan = qa.load_plan(qa.COLLECTIONS["heldout"])
    for key, spec in plan["sources"].items():
        path = root/"markdown"/key/(key+".md")
        source = pdf_dir/(key+".pdf")
        pages = qa._pages(source, spec)
        for tag, target in layouts._roster(key, pages).items():
            labels[tag][key] = target
        chunks, snapshot = prepare_converted_document(source, path, converted/key, len(pages), [], reuse=spec)
        versions.add((snapshot["config"], snapshot["converter"]))
        for hit in chunks:
            hit["meta"]["source_path"] = str(path)
        qa.write_doc_chunks(db, key, chunks)
        manifest[key] = {"path": str(path), "num_chunks": len(chunks), "index_status": "ready"}
    if len(versions) != 1 or sum(map(len, labels.values())) != 166 or len(labels) != 55:
        raise ValueError("Unexpected figure inventory or mixed conversion versions")
    qa.save_docs_index(db, manifest)
    return db, labels, {k: v["path"] for k, v in manifest.items()}


def _match(hit: dict, text: str, tag: str, owners: dict, paths: dict) -> str:
    meta = hit["meta"]
    key = Path(meta["source_path"]).stem
    if (key not in owners or meta["source_path"] != paths[key] or meta.get("page_start") != owners[key][0]
            or meta.get("page_end") != owners[key][0]):
        return ""
    return key if layouts._label(text) == (tag, owners[key][1]) else ""


def _score(turn, owners, paths, tag, paper):
    from kb.evidence_precision import cited_passage

    trace, hits = turn["agent_trace"], turn["hits"]
    if (trace["status"] != "done" or any(p["calls"] for p in trace.get("phase_metrics", {}).values())
            or len(hits) > 6 or (paper and any(h["meta"]["source_path"] != paths[paper] for h in hits))):
        raise ValueError("Nonlocal turn or out-of-scope candidate")
    shown = []

    def covers(hit, _):
        shown.append(_match(hit, hit["text"], tag, owners, paths))
        return False

    n, _ = visible_groups(turn["answer"], hits, [{}], covers)
    if n != len(shown) or n > 4:
        raise ValueError("Unexpected number of displayed citations")
    found = sorted({key for h in hits for s in h["text"].splitlines() if (key := _match(h, s, tag, owners, paths))})
    quoted = [_match(h, cited_passage(h), tag, owners, paths) for h in hits]
    return dict(tag=tag, paper=paper, expected=len(owners), candidates=len(hits), visible=n,
                found=found, quoted=quoted, shown=shown, lead=bool(shown and shown[0]),
                notice="Several papers use this figure number" in turn["answer"])


def _totals(rows):
    captures = {key: sum(len(set(row[key]) - {""}) for row in rows) for key in ("found", "quoted", "shown")}
    return dict(queries=len(rows), covered=sum(any(r["shown"]) for r in rows),
                max_visible=sum(min(4, r["expected"]) for r in rows),
                max_candidates=sum(min(6, r["expected"]) for r in rows), **captures,
                **{key: sum(r[key] for r in rows) for key in ("lead", "notice", "visible", "candidates", "expected")})


def _run(root, pdf_dir, converted):
    from kb.agent.runner import run_research_agent

    db, labels, paths = _prepare(root, pdf_dir, converted)
    results = {}
    for scope in ("current_paper", "library"):
        rows = []
        for tag, expected in sorted(labels.items()):
            for paper in expected if scope == "current_paper" else ("",):
                owners = {paper: expected[paper]} if paper else expected
                turn = run_research_agent(f"What does Figure {tag} show?", db_dir=db, settings=None,
                                          external_supplement_mode="disabled", query_scope=scope, top_k=6,
                                          current_source_path=paths.get(paper, ""))
                rows.append(_score(turn, owners, paths, tag, paper))
        results[scope] = {"totals": _totals(rows), "rows": rows}
    return results


def audit(pdf_dir: Path, converted: Path) -> dict:
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        environment = offline._environment(root)
        environment.update(KB_MD_DIR=str(root/"markdown"), KB_DB_DIR=str(root/"db"))
        with patch.dict(os.environ, environment, clear=True), offline._local_network():
            return _run(root, pdf_dir, converted)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--converted-dir", type=Path, required=True)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    results = audit(args.pdf_dir, args.converted_dir)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if args.report_only:
        return 0
    for record in results.values():
        summary = record["totals"]
        if (summary["lead"] != summary["queries"] or summary["shown"] != summary["max_visible"]
                or summary["quoted"] != summary["max_candidates"]
                or not all(r["notice"] == (r["expected"] > 1) for r in record["rows"])):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
