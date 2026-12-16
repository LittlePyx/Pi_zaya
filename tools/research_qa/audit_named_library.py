"""Compare retrieval by an explicit title with a library-wide search on the same questions.

By default the user quotes the title. The optional paired control omits the
title prefix but leaves the original questions and corpus metadata intact.
No target path, question identifiers, answers or annotations enter the product.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa import audit_qasper_holdout as qa
from tools.research_qa.visible_evidence_control import LocalTurn, sentence_goals, sentence_scores


def _unique(records: dict):
    titles = {k: " ".join((v.get("title") or "").split()).casefold() for k, v in records.items()}
    counts = Counter(titles.values())
    for paper, title in sorted(titles.items()):
        if title and counts[title] == 1:
            rows = qa.paragraphs(paper, records[paper])
            if rows:
                for row in rows:
                    row["meta"]["title"] = records[paper]["title"]
                yield paper, rows


def _score(turn: LocalTurn, paper: str, pair: list[tuple], lines: list[dict]) -> dict:
    positions = []
    for i, hit in enumerate(turn.hits):
        meta = hit["meta"]
        if meta["chunk_id"].split("/", 1)[0] + ".md" != meta["source_path"]:
            raise ValueError("Unexpected paragraph attribution")
        if meta["source_path"] == paper + ".md":
            positions.append(i)
    scores = turn.paragraph_scores([ids for _, _, ids in pair])
    scores.update({"sentence_" + k: v for k, v in sentence_scores(turn, lines).items()})
    return {
        "source_first": int(0 in positions),
        "source_found": int(bool(positions)),
        "source_shown": int(any(i in turn.displayed for i in positions)),
        "scores": scores,
    }


def evaluate(records: dict, db: Path, *, without_title: bool = False) -> dict:
    from kb.agent.runner import run_research_agent
    from kb.store import save_docs_index, write_doc_chunks

    manifest, cases, targets = {}, {}, {}
    check = qa.training_partition(records, check=True)
    for paper, rows in _unique(records):
        write_doc_chunks(db, paper, rows)
        manifest[paper] = {"num_chunks": len(rows), "index_status": "ready"}
        if paper not in check:
            continue
        record = records[paper]
        pair = qa.disjoint_pair(rows, record["qas"])
        if not pair:
            continue
        prompt = " ".join(q if q.endswith("?") else q + "?" for _, q, _ in pair)
        lines = sentence_goals(rows, record["qas"], pair)
        if not without_title:
            prompt = f'In the paper "{record["title"]}", {prompt}'
        cases[paper] = (prompt, pair, lines)
        targets[paper] = [(uid, sorted(ids)) for uid, _, ids in pair]
    if not targets:
        raise ValueError("No eligible question pair")
    save_docs_index(db, manifest)
    details = {}
    for paper, (prompt, pair, lines) in cases.items():
        result = run_research_agent(
            prompt, db_dir=db, settings=None, top_k=6, external_supplement_mode="disabled", query_scope="library",
        )
        details[paper] = _score(LocalTurn.read_library(result), paper, pair, lines)
    metrics = next(iter(details.values()))["scores"]
    return {
        "title_prefix": not without_title,
        "papers": len(manifest), "chunks": sum(v["num_chunks"] for v in manifest.values()),
        "pairs": len(details), "selection_sha256": hashlib.sha256(json.dumps(targets, sort_keys=True).encode()).hexdigest(),
        "sources": {key: sum(v[key] for v in details.values())
                    for key in ("source_first", "source_found", "source_shown")},
        "results": {key: {"groups": sum(sum(v["scores"][key]) for v in details.values()),
                          "both": sum(all(v["scores"][key]) for v in details.values())}
                    for key in metrics},
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--without-title", action="store_true", help="Use the same questions without a title prefix")
    args = parser.parse_args()
    records = qa.load_records(args.train, "train")
    with TemporaryDirectory() as root:
        with patch.dict(os.environ, qa._environment(Path(root)), clear=True), qa._local_network():
            result = evaluate(records, Path(root) / "db", without_title=args.without_title)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
