"""Offline Chinese compound coverage. Keep each goal's index fixed across all six orders."""
from __future__ import annotations

import argparse
import hashlib
import itertools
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

from tools.research_qa.audit_compound_pages import DIGEST, FIXTURE, STAGES, _goals, _trace
from tools.research_qa.audit_default_local_turns import _environment, _local_network
from tools.research_qa.visible_evidence_control import ask

SOURCES = ROOT / "docs" / "zh_coverage_cvpr25_v1.json"
SOURCE_DIGEST = "a871bde77da2c8318b92eeb3662e6770888b6dae137806888045b6368f144bbe"
QUESTIONS = SOURCES.with_name("zh_coverage_cvpr25_questions_v1.json")
REPEAT_SOURCES = SOURCES.with_name("zh_coverage_cvpr24_v1.json")
REPEAT_DIGEST = "333879f0331a2e722b3ea8033334c1f2784dd2ae82498fa1a0a685fef1c0a35d"
REPEAT_QUESTIONS = SOURCES.with_name("zh_coverage_cvpr24_questions_v1.json")
METHOD_SOURCES = SOURCES.with_name("zh_coverage_cvpr23_v1.json")
METHOD_DIGEST = "31c1458d2c3e612947895401d03eaf7d25e97cfb971ea0c921a3a39359990169"
METHOD_QUESTIONS = SOURCES.with_name("zh_coverage_cvpr23_questions_v1.json")
FAIR_SOURCES = SOURCES.with_name("zh_coverage_iccv23_v1.json")
FAIR_DIGEST = "c750550e8eb1d4ba0e8b42d8b2b96ec062df7d2bbff411fb8f545ecaa67ec7a9"
FAIR_QUESTIONS = SOURCES.with_name("zh_coverage_iccv23_questions_v1.json")
RECALL_SOURCES = SOURCES.with_name("zh_coverage_iccv21_v1.json")
RECALL_DIGEST = "c463a348230b5dc331cc5fc8d9b316cae609005d559cf479ab177e2a1b3a9b23"
RECALL_QUESTIONS = SOURCES.with_name("zh_coverage_iccv21_questions_v1.json")
ORDERS = tuple("".join(order) for order in itertools.permutations("123"))


def _read(path: Path, digest: str) -> dict:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if not digest or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Invalid registered digest for {path.name}")
    return json.loads(data)


def _registry(*, repeat: bool, methods: bool, fair: bool, recall: bool) -> tuple[Path, str, Path]:
    if recall:
        return RECALL_SOURCES, RECALL_DIGEST, RECALL_QUESTIONS
    if fair:
        return FAIR_SOURCES, FAIR_DIGEST, FAIR_QUESTIONS
    if methods:
        return METHOD_SOURCES, METHOD_DIGEST, METHOD_QUESTIONS
    if repeat:
        return REPEAT_SOURCES, REPEAT_DIGEST, REPEAT_QUESTIONS
    return SOURCES, SOURCE_DIGEST, QUESTIONS


def _papers(
    questions_digest: str | None, *, repeat: bool = False, methods: bool = False,
    fair: bool = False, recall: bool = False,
) -> dict:
    if not questions_digest:
        return {k: v for k, v in _read(FIXTURE, DIGEST).items() if k.startswith("a")}
    manifest, digest, questions = _registry(repeat=repeat, methods=methods, fair=fair, recall=recall)
    sources = _read(manifest, digest)
    labels = _read(questions, questions_digest)
    if labels.keys() != sources.keys():
        raise ValueError("Incorrect paper selection")
    return {key: {**spec, "questions": labels[key]} for key, spec in sources.items()}


def summarize(details: dict, key: str) -> dict:
    """Stable coverage requires the same goals, not just equal totals."""
    rows = list(details.values())
    orders = [[tuple(row[o][key]) for o in ORDERS] for row in rows]
    singles = [tuple(row["single"][key]) for row in rows]
    return {
        "single": sum(map(sum, singles)),
        "forward": sum(sum(m[0]) for m in orders),
        "complete": sum(all(m[0]) for m in orders),
        "all_orders": sum(sum(map(sum, m)) for m in orders),
        "complete_turns": sum(sum(map(all, m)) for m in orders),
        "always_complete": sum(all(map(all, m)) for m in orders),
        "varying_papers": sum(len(set(m)) > 1 for m in orders),
        "lost_from_single": sum(a and not b for s, m in zip(singles, orders) for a, b in zip(s, m[0])),
    }


def evaluate(
    pdfs: Path, root: Path, digest: str | None, register: bool, *, repeat: bool = False,
    methods: bool = False, fair: bool = False, recall: bool = False, replay_links: bool = False,
) -> dict:
    from kb.retriever_cache import clear_retriever_cache
    from kb.store import save_docs_index, write_doc_chunks
    from tools.research_qa.audit_multi_evidence import _chunks, _pages

    flags = dict(repeat=repeat, methods=methods, fair=fair, recall=recall)
    papers = _papers(digest, **flags)
    _, source_digest, _ = _registry(**flags)
    if len(papers) != 18 or len({p["sha256"] for p in papers.values()}) != len(papers):
        raise ValueError("Invalid paper count")
    details = {}
    replay = Counter()
    for name, spec in papers.items():
        pages = _pages(pdfs / f"{name}.pdf", spec)
        goals = _goals(pages, spec)
        prompts = [q["zh"] for q in spec["questions"]]
        if len(set(prompts)) != 3 or any(not p.endswith("？") or p.count("？") != 1 for p in prompts):
            raise ValueError("Expected three Chinese questions")
        if register:
            continue
        db = root / name
        rows = _chunks(pages, name)
        write_doc_chunks(db, name, rows)
        save_docs_index(db, {name: {"num_chunks": len(rows), "index_status": "ready"}})
        try:
            probes = [_trace(ask(db, name, p), rows, [g]) for p, g in zip(prompts, goals)]
            details[name] = {"single": {k: [t[k][0] for t in probes] for k in STAGES}}
            for order in ORDERS:
                prompt = "".join(prompts[int(i) - 1] for i in order)
                details[name][order] = _trace(ask(db, name, prompt), rows, goals)
                if replay_links:
                    from tools.research_qa.audit_compound_links import _replay

                    replay.update(_replay(db, name, prompt))
        finally:
            clear_retriever_cache()
    if replay_links and (replay["turns"] != len(papers) * len(ORDERS) or replay["empty"] or not replay["links"]):
        raise ValueError(f"Incomplete citation replay: {dict(replay)}")
    return {**({"replay": dict(replay)} if replay_links else {}), "papers": len(papers), "pages": sum(p["pages"] for p in papers.values()),
            "questions_digest": digest or DIGEST, "source_digest": source_digest if digest else DIGEST,
            "totals": {k: summarize(details, k) for k in STAGES} if details else {}, "details": details}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true", help="Previous ICCV development set only")
    mode.add_argument("--holdout", metavar="SHA256", help="Frozen question file digest, LF normalized")
    mode.add_argument("--repeat", metavar="SHA256", help="CVPR 2024 replication question digest")
    mode.add_argument("--methods", metavar="SHA256", help="CVPR 2023 method question digest")
    mode.add_argument("--fair", metavar="SHA256", help="ICCV 2023 Chinese coverage question digest")
    mode.add_argument("--recall", metavar="SHA256", help="ICCV 2021 method recall question digest")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--register-only", action="store_true")
    checks.add_argument("--replay-links", action="store_true", help="Verify citation page and text after API rendering")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="pi-zaya-order-") as temp:
        root = Path(temp).resolve()
        with patch.dict(os.environ, _environment(root), clear=True), _local_network():
            result = evaluate(args.pdfs.resolve(), root, args.holdout or args.repeat or args.methods or args.fair or args.recall,
                              args.register_only, repeat=bool(args.repeat), methods=bool(args.methods),
                              fair=bool(args.fair), recall=bool(args.recall), replay_links=args.replay_links)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
