"""Offline multi-question audit on separately supplied ICCV and CVPR papers.

The product receives just the original questions and selected paper. Only the
scorer sees the page and sentence annotations. Never emit paper or answer text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa.audit_default_local_turns import _environment, _local_network
from tools.research_qa.visible_evidence_control import LocalTurn, _contains, ask

FIXTURE = ROOT / "docs" / "multi_evidence_iccv25_cvpr26_v1.json"
DIGEST = "24dce00397a8eb12624b722fb73ad7162aecfb3321509cce160b4fd4cee46d61"
STAGES = ("indexed", "found", "preview", "selected", "shown")


def _goals(pages: list[str], spec: dict) -> list[tuple[int, str]]:
    result = []
    for q in spec["questions"]:
        page, start = q["page"], q["start"]
        text = " ".join(pages[page - 1].split())
        line = text[start:start + q["size"]]
        if (len(line) < 40 or text.count(line) != 1 or hashlib.sha256(line.encode()).hexdigest() != q["digest"]):
            raise ValueError("Target is no longer a unique intact span on the original page")
        result.append((page, line))
    if len(result) != 3 or len(set(result)) != 3:
        raise ValueError("Expected three independent targets")
    return result


def _has(row: dict, page: int, line: str) -> bool:
    meta = row["meta"]
    return (meta["page_start"] == meta["page_end"] == page and line in " ".join(row["text"].split()))


def _trace(turn: LocalTurn, rows: list[dict], goals: list[tuple[int, str]]) -> dict:
    from kb.agent.tools import _extract_readable_evidence_sentence

    scores = {key: [] for key in STAGES}
    for page, line in goals:
        locations = {row["id"] for row in rows if _has(row, page, line)}
        found = {i for i, hit in enumerate(turn.hits) if hit["meta"]["chunk_id"] in locations
                 and _has(hit, page, line)}
        selected = found.intersection(turn.displayed)
        preview = {i for i in found if _contains(_extract_readable_evidence_sentence(turn.hits[i]), {line})}
        shown = {i for i in selected if _contains(turn.displayed[i], {line})}
        for key, hits in zip(STAGES, (locations, found, preview, selected, shown)):
            scores[key].append(int(bool(hits)))
    return scores


def evaluate(pdfs: Path, root: Path, split: str, *, register_only: bool = False) -> dict:
    from kb.retriever_cache import clear_retriever_cache
    from kb.store import save_docs_index, write_doc_chunks
    from tools.research_qa.audit_multi_evidence import _chunks, _pages

    data = FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("The question manifest has changed")
    papers = {k: s for k, s in json.loads(data).items() if k.startswith(split)}
    if len(papers) != 18 or len({s["sha256"] for s in papers.values()}) != len(papers):
        raise ValueError("Incomplete or repeated paper")
    details = {}
    for name, spec in papers.items():
        pages = _pages(pdfs / f"{name}.pdf", spec)
        goals = _goals(pages, spec)
        if register_only:
            continue
        rows = _chunks(pages, name)
        db = root / name
        write_doc_chunks(db, name, rows)
        save_docs_index(db, {name: {"num_chunks": len(rows), "index_status": "ready"}})
        try:
            modes = {}
            for lang in ("en", "zh"):
                questions = [q[lang] for q in spec["questions"]]
                singles = [_trace(ask(db, name, q), rows, [goal]) for q, goal in zip(questions, goals)]
                modes[lang + "_single"] = {k: [s[k][0] for s in singles] for k in STAGES}
                for mode, order in (("pair", (0, 1)), ("triple", (0, 1, 2)), ("reverse", (2, 1, 0))):
                    query = (" " if lang == "en" else "").join(questions[i] for i in order)
                    turn = ask(db, name, query)
                    modes[lang + "_" + mode] = _trace(turn, rows, goals[:len(order)])
            details[name] = modes
        finally:
            clear_retriever_cache()
    totals = {}
    for mode in next(iter(details.values()), {}):
        totals[mode] = {
            key: {"groups": sum(sum(d[mode][key]) for d in details.values()),
                  "complete": sum(all(d[mode][key]) for d in details.values())}
            for key in STAGES
        }
    return {"split": split, "papers": len(papers), "pages": sum(s["pages"] for s in papers.values()),
            "manifest": DIGEST, "totals": totals, "details": details}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", type=Path, help="Directory containing a01.pdf to a18.pdf or b01.pdf to b18.pdf")
    parser.add_argument("--split", choices=["a", "b"], required=True)
    parser.add_argument("--register-only", action="store_true", help="Verify inputs without asking any questions")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="pi-zaya-compound-") as temp:
        root = Path(temp).resolve()
        with patch.dict(os.environ, _environment(root), clear=True), _local_network():
            result = evaluate(args.pdfs.resolve(), root, args.split, register_only=args.register_only)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
