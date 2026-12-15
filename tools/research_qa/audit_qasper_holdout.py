"""Offline paragraph-retrieval controls on the official AllenAI QASPER v0.3 files.

See https://aclanthology.org/2021.naacl-main.365/ (Dasigi et al., 2021).
No dataset text is redistributed. Never use the development questions to tune
the product. Candidate and displayed hits are paragraph IDs, not judgments of
answer correctness or PDF page locations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa.audit_default_local_turns import _environment, _local_network

DIGESTS = {
    "dev": "2ae7ee62a65b1c4225791c70de80c2aad4e8998cf1fd4f09a53103db4f21af93",
    "train": "9458bfe76074a8fa8d1685af02bcc73537aa6d338ad20591dfaff1946bc88bf4",
    "test": "6e29ad410e6e39aa1936017fb965b30a20eb2e7751997f55b97c9d281aa884e5",
}


def load_records(path: Path, split: str) -> dict:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != DIGESTS[split]:
        raise ValueError(f"Expected the unmodified QASPER {split} v0.3 JSON")
    return json.loads(content)


def training_partition(records: dict, *, check: bool) -> dict:
    """Separate the follow-up controls by paper ID, before pairing or scoring."""
    return {k: v for k, v in records.items() if hashlib.sha256(k.encode("utf8")).digest()[0] % 2 == int(check)}


def paragraphs(paper: str, record: dict) -> list[dict]:
    if not re.fullmatch(r"\d{4}\.\d{4,5}", paper):
        raise ValueError("Unexpected arXiv identifier")
    rows = []
    for section in record["full_text"]:
        for raw in section["paragraphs"]:
            text = " ".join((raw or "").split())
            if text:
                identity = f"{paper}/{len(rows)}"
                rows.append({"id": identity, "text": text, "meta": {
                    "source_path": paper + ".md", "chunk_id": identity,
                }})
    return rows


def disjoint_pair(rows: list[dict], questions: list[dict]) -> list[tuple[str, str, set[str]]]:
    """One stable pair per paper, without shared evidence or ambiguous matches."""
    counts = Counter(row["text"] for row in rows)
    unique = {r["text"]: r["id"] for r in rows if counts[r["text"]] == 1 and len(r["text"]) > 40}
    eligible = []
    for question in questions:
        answers = [a["answer"] for a in question["answers"]]
        if any(a["unanswerable"] for a in answers):
            continue
        spans = {" ".join(p.split()) for a in answers for p in a["evidence"] if p}
        ids = {unique[p] for p in spans if p in unique}
        if ids:
            eligible.append((question["question_id"], question["question"].strip(), ids))
    for a, b in combinations(sorted(eligible, key=lambda item: item[0]), 2):
        if a[1] and b[1] and a[1] != b[1] and a[2].isdisjoint(b[2]):
            return [a, b]
    return []


def _audit_turn(db: Path, paper: str, prompt: str, goals: list[set[str]]) -> dict:
    from kb.agent.runner import run_research_agent

    source = paper + ".md"
    result = run_research_agent(
        prompt, db_dir=db, settings=None, top_k=6, external_supplement_mode="disabled",
        query_scope="current_paper", current_source_path=source,
    )
    hits, trace = result["hits"], result["agent_trace"]
    if trace["status"] != "done" or any(r["calls"] for r in trace.get("phase_metrics", {}).values()):
        raise ValueError("Unexpected status or external call")
    if any(h["meta"]["source_path"] != source for h in hits) or len(hits) > 6:
        raise ValueError("Source or candidate limit violated")
    shown = [int(n) for n in re.findall(r"^-[^\n]* \[(\d+)\]\.$", result["answer"], re.M)]
    if any(not 1 <= n <= len(hits) for n in shown) or len(shown) > 4:
        raise ValueError("Displayed citation has no candidate or exceeds the display budget")
    # The store issues sequential storage IDs. The source paragraph's ID is
    # preserved in metadata and must be the basis for all comparisons.
    source_ids = [h["meta"]["chunk_id"] for h in hits]
    return {
        metric: [int(bool(set(ids) & targets)) for targets in goals]
        for metric, ids in (("found", source_ids), ("shown", [source_ids[i - 1] for i in shown]))
    }


def evaluate(records: dict, root: Path, *, register_only: bool) -> dict:
    manifest = {}
    scores = {}
    for paper, record in sorted(records.items()):
        rows = paragraphs(paper, record)
        pair = disjoint_pair(rows, record["qas"])
        if not pair:
            continue
        manifest[paper] = [(uid, sorted(ids)) for uid, _, ids in pair]
        if register_only:
            continue
        from kb.retriever_cache import clear_retriever_cache
        from kb.store import save_docs_index, write_doc_chunks

        db = root / paper
        write_doc_chunks(db, paper, rows)
        save_docs_index(db, {paper: {"num_chunks": len(rows), "index_status": "ready"}})
        # Only the original words enter the product. IDs are kept by the scorer.
        prompt = " ".join(q if q.endswith("?") else q + "?" for _, q, _ in pair)
        together = _audit_turn(db, paper, prompt, [ids for _, _, ids in pair])
        singles = [_audit_turn(db, paper, q, [ids]) for _, q, ids in pair]
        scores[paper] = {"paired": together,
                         "single": {key: [r[key][0] for r in singles] for key in ("found", "shown")}}
        clear_retriever_cache()
    summary = {}
    for mode in ("paired", "single"):
        if scores:
            summary[mode] = {
                metric: {"groups": sum(sum(r[mode][metric]) for r in scores.values()),
                         "both": sum(all(r[mode][metric]) for r in scores.values())}
                for metric in ("found", "shown")
            }
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf8")).hexdigest()
    return {"papers": len(manifest), "selection_sha256": digest, "results": summary, "details": scores}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--split", choices=("dev", "train-study", "train-check", "test"), default="dev")
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    records = load_records(args.corpus, args.split.split("-")[0])
    if args.split.startswith("train-"):
        records = training_partition(records, check=args.split == "train-check")
    with TemporaryDirectory(prefix="pi-zaya-qasper-") as temp:
        root = Path(temp).resolve()
        with patch.dict(os.environ, _environment(root), clear=True), _local_network():
            print(json.dumps(evaluate(records, root, register_only=args.register_only), indent=2))


if __name__ == "__main__":
    main()
