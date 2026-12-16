"""Offline library-size sweep with the frozen mixed questions and QASPER paragraphs.

Run once per size in a fresh process. Times exclude PDF extraction, fixture setup
and scoring. Memory is the process high-water mark, including fixture setup.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa import audit_default_local_turns as offline
from tools.research_qa.audit_qasper_holdout import load_records, paragraphs


def _peak_mb() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("faults", wintypes.DWORD), ("peak_working_set", ctypes.c_size_t),
                ("rest", ctypes.c_size_t * 7),
            ]

        process = ctypes.WinDLL("kernel32").GetCurrentProcess
        process.restype = wintypes.HANDLE
        get_info = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        get_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        data = Counters()
        data.cb = ctypes.sizeof(data)
        if not get_info(process(), ctypes.byref(data), data.cb):
            raise OSError("Cannot measure peak working set")
        size = data.peak_working_set
    else:
        import resource

        size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            size *= 1024
    return round(size / 1024 ** 2, 1)


def _digest(rows: list[dict]) -> str:
    value = " ".join(" ".join(row["text"] for row in rows).casefold().split())
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _distractors(records: dict, existing: set[str], digests: set[str], titles: set[str] | None = None):
    if titles is None:
        titles = set()
    for key in sorted(records):
        if key in existing:
            continue
        record = records[key]
        title = " ".join(str(record.get("title") or "").casefold().split())
        if title and title in titles:
            continue
        rows = paragraphs(key, record)
        if not rows:
            continue
        sha = _digest(rows)
        if sha in digests:
            continue
        titles.add(title)
        digests.add(sha)
        yield key, rows


def _prepare(
    db: Path, pdf_dir: Path, train: Path, size: int | None, *, alternate: tuple[Path, Path] | None = None,
) -> tuple[list[dict], dict]:
    from tools.research_qa import audit_multi_evidence as qa

    plan, dirs = offline._fixture("mixed")
    if size is not None and size < len(dirs):
        raise ValueError("The mixed library needs at least 25 papers")
    db.mkdir()
    manifest, digests = {}, set()

    def add(paper: str, rows: list[dict]) -> None:
        qa.write_doc_chunks(db, paper, rows)
        manifest[paper] = {"num_chunks": len(rows), "index_status": "ready"}

    for key, spec in plan["sources"].items():
        pages = qa._pages(pdf_dir / dirs[key] / (key + ".pdf"), spec)
        rows = qa._chunks(pages, key)
        digests.add(_digest(rows))
        add(key, rows)
    splits = [("train", train)]
    if alternate:
        splits = [("test", alternate[0]), ("dev", alternate[1]), *splits]
    titles: set[str] = set()
    counts = {}
    for split, path in splits:
        if size == len(manifest):
            break
        start = len(manifest)
        for key, rows in _distractors(load_records(path, split), set(manifest), digests, titles):
            add(key, rows)
            if size == len(manifest):
                break
        counts[split] = len(manifest) - start
    if size is not None and size != len(manifest):
        raise ValueError("Size exceeds the number of unique nonempty papers")
    qa.save_docs_index(db, manifest)
    return plan["cases"], {
        "added_by_split": counts,
        "papers": len(manifest), "chunks": sum(r["num_chunks"] for r in manifest.values()),
        "corpus_digest": hashlib.sha256("".join(sorted(digests)).encode("ascii")).hexdigest(),
    }


def _measure(db: Path, cases: list[dict], corpus: dict, repeats: int) -> dict:
    from kb.agent.runner import run_research_agent
    from kb.retriever_cache import clear_retriever_cache, get_cached_retriever
    from tools.research_qa.offline_turn_audit import visible_groups

    clear_retriever_cache()
    gc.collect()
    t0 = time.perf_counter()
    retriever, n, _ = get_cached_retriever(db)
    cold_index_ms = (time.perf_counter() - t0) * 1000
    if n != corpus["chunks"]:
        raise ValueError("Index size mismatch")

    def run(case: dict) -> tuple[float, dict]:
        start = time.perf_counter()
        turn = run_research_agent(case["query"], db_dir=db, top_k=6, settings=None,
                                  query_scope="library", external_supplement_mode="disabled")
        elapsed = (time.perf_counter() - start) * 1000
        trace = turn["agent_trace"]
        if trace["status"] != "done" or any(p["calls"] for p in trace.get("phase_metrics", {}).values()):
            raise ValueError("Expected an offline evidence turn")
        hits = turn["hits"]
        if not 0 < len(hits) <= 6 or visible_groups(turn["answer"], hits, case["groups"], offline._covers)[0] > 4:
            raise ValueError("Invalid candidate or preview count")
        groups = offline._matched_groups(turn["answer"], hits, case["groups"])
        return elapsed, groups

    first_ms, first = run(cases[0])
    times, scores = [], {cases[0]["id"]: first}
    for _ in range(repeats):
        for case in cases:
            elapsed, row = run(case)
            times.append(elapsed)
            if scores.setdefault(case["id"], row) != row:
                raise ValueError("Unstable coverage between repeated runs")
    if get_cached_retriever(db)[0] is not retriever:
        raise ValueError("Index rebuilt during warm queries")
    totals = {}
    for stage in ("found", "quoted", "shown"):
        totals[stage] = sum(len(v[stage]) for v in scores.values())
        totals[stage + "_complete"] = sum(len(scores[q["id"]][stage]) == len(q["groups"]) for q in cases)
    return {
        **corpus, "questions": len(cases), "groups": sum(len(c["groups"]) for c in cases),
        "cold_index_ms": round(cold_index_ms, 1), "first_query_ms": round(first_ms, 1), "warm_calls": len(times),
        "p50_ms": round(statistics.median(times), 1),
        "p95_ms": round(sorted(times)[math.ceil(0.95 * len(times)) - 1], 1),
        "peak_rss_mib": _peak_mb(), **totals, "by_question": scores,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf-dir", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--alternate-test", type=Path, help="Use test, then dev, then train distractors")
    p.add_argument("--alternate-dev", type=Path)
    p.add_argument("--size", default="all", help="Final number of papers, 25 or more, or all")
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    if bool(args.alternate_test) != bool(args.alternate_dev):
        p.error("Use --alternate-test and --alternate-dev together")
    alternate = (args.alternate_test, args.alternate_dev) if args.alternate_test else None
    if not 1 <= args.repeats <= 20:
        p.error("Expected 1 to 20 repetitions")
    with TemporaryDirectory() as root:
        db = Path(root) / "db"
        with patch.dict(os.environ, offline._environment(Path(root)), clear=True), offline._local_network():
            size = None if args.size == "all" else int(args.size)
            cases, corpus = _prepare(db, args.pdf_dir, args.train, size, alternate=alternate)
            result = _measure(db, cases, corpus, args.repeats)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
