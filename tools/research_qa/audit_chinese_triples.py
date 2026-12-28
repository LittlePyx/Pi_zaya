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

REGISTRIES = {
    "holdout": ("cvpr25", "a871bde77da2c8318b92eeb3662e6770888b6dae137806888045b6368f144bbe"),
    "repeat": ("cvpr24", "333879f0331a2e722b3ea8033334c1f2784dd2ae82498fa1a0a685fef1c0a35d"),
    "methods": ("cvpr23", "31c1458d2c3e612947895401d03eaf7d25e97cfb971ea0c921a3a39359990169"),
    "fair": ("iccv23", "c750550e8eb1d4ba0e8b42d8b2b96ec062df7d2bbff411fb8f545ecaa67ec7a9"),
    "recall": ("iccv21", "c463a348230b5dc331cc5fc8d9b316cae609005d559cf479ab177e2a1b3a9b23"),
    "replication": ("wacv24", "572c7dfc25f7aa23a64d8a060d62ef1260dda0b9971b9f6319811ad5534b3e16"),
    "whole": ("wacv23", "a06f32669d66d32032c2e5e68854ae69d0a0b419af1f9a64156d21941e070da8"),
    "retention": ("arxiv24", "13dfc167846de347ce5f30180bef2ddc3eba0af07d3127f5b8e35195dee0336e"),
    "admission": ("arxiv24feb", "3b62aa22b2c19b895410b0137dcae367be038ee7cecdb8fa7d2a6b9e931ef621"),
    "depth": ("arxiv24mar", "1885e40bcf852581c120d4e777680ab297161aead5d16e0903c3da8d815c06f7"),
    "support": ("arxiv24apr", "c6de194e15250aabd0118e5685a20a81f6535729cd2c24efed1e64beb32226f7"),
    "independence": ("arxiv24may", "b8d5427d844b6d3c1983ead6dfb61eeb36e51bfa6df50c13385e76afae14535e"),
    "recovery": ("arxiv24jun", "edc1d4cd1c2d9eea3be464ebe2f9145983cdd0bfc2d08e96a265adf3ff602245"),
}
ORDERS = tuple("".join(order) for order in itertools.permutations("123"))


def _read(path: Path, digest: str) -> dict:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if not digest or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Invalid registered digest for {path.name}")
    return json.loads(data)


def _papers(split: str, questions_digest: str | None) -> tuple[dict, str]:
    if split == "dev":
        return {k: v for k, v in _read(FIXTURE, DIGEST).items() if k.startswith("a")}, DIGEST
    stem, digest = REGISTRIES[split]
    docs = ROOT / "docs"
    sources = _read(docs / f"zh_coverage_{stem}_v1.json", digest)
    labels = _read(docs / f"zh_coverage_{stem}_questions_v1.json", questions_digest or "")
    if labels.keys() != sources.keys():
        raise ValueError("Incorrect paper selection")
    return {key: {**spec, "questions": labels[key]} for key, spec in sources.items()}, digest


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
    pdfs: Path, root: Path, digest: str | None, register: bool, *, split: str, replay_links: bool = False,
) -> dict:
    from kb.retriever_cache import clear_retriever_cache
    from kb.store import save_docs_index, write_doc_chunks
    from tools.research_qa.audit_multi_evidence import _chunks, _pages

    papers, source_digest = _papers(split, digest)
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
            "questions_digest": digest or DIGEST, "source_digest": source_digest,
            "totals": {k: summarize(details, k) for k in STAGES} if details else {}, "details": details}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true", help="Previous ICCV development set only")
    for split, (stem, _) in REGISTRIES.items():
        mode.add_argument(f"--{split}", metavar="SHA256", help=f"{stem} frozen question digest, LF normalized")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--register-only", action="store_true")
    checks.add_argument("--replay-links", action="store_true", help="Verify citation page and text after API rendering")
    args = parser.parse_args()
    split = "dev" if args.dev else next(key for key in REGISTRIES if getattr(args, key) is not None)
    digest = None if args.dev else getattr(args, split)
    with TemporaryDirectory(prefix="pi-zaya-order-") as temp:
        root = Path(temp).resolve()
        with patch.dict(os.environ, _environment(root), clear=True), _local_network():
            result = evaluate(args.pdfs.resolve(), root, digest, args.register_only,
                              split=split, replay_links=args.replay_links)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
