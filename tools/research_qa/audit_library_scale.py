"""Offline library-size sweep with the frozen mixed questions and QASPER paragraphs.

Run once per size in a fresh process. Times exclude PDF extraction, fixture setup
and scoring. --isolate-queries excludes PDF preparation from peak process RSS.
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


def _result_digest(turn: dict) -> str:
    """Compare all ranked passages, scores, metadata and actual answer, excluding runtime traces."""
    payload = json.dumps([turn["answer"], turn["hits"]], ensure_ascii=False, allow_nan=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_slots(turn: dict, groups: list[dict]) -> dict:
    """Look only at paper identity here. The group scores still require page and text."""
    from tools.research_qa.visible_evidence_control import LocalTurn

    checked = LocalTurn.read_library(turn)
    targets = {g["paper"] for g in groups}
    papers = [Path(h["meta"]["source_path"]).stem for h in checked.hits]
    visible = [papers[i] for i in checked.displayed]
    return {
        "first_candidate": int(bool(papers) and papers[0] in targets),
        "first_visible": int(bool(visible) and visible[0] in targets),
        "candidate_count": len(papers),
        "matching_candidates": sum(p in targets for p in papers),
        "visible_count": len(visible),
        "matching_visible": sum(p in targets for p in visible),
        "all_targets_visible": int(targets <= set(visible)),
    }


def _measure(db: Path, cases: list[dict], corpus: dict, repeats: int, *, timings=False) -> dict:
    from kb.agent.runner import run_research_agent
    from kb.retriever_cache import clear_retriever_cache, get_cached_retriever
    from tools.research_qa.offline_turn_audit import visible_groups

    clear_retriever_cache()
    gc.collect()
    t0, c0 = time.perf_counter(), time.process_time()
    retriever, n, _ = get_cached_retriever(db)
    cold_index_ms = (time.perf_counter() - t0) * 1000
    cold_cpu_ms = (time.process_time() - c0) * 1000
    index_peak = _peak_mb()
    if n != corpus["chunks"]:
        raise ValueError("Index size mismatch")

    samples, hashes, positions = [], {}, {}

    def run(case: dict, repeat: int) -> tuple[float, dict]:
        start, cpu = time.perf_counter(), time.process_time()
        turn = run_research_agent(case["query"], db_dir=db, top_k=6, settings=None,
                                  query_scope="library", external_supplement_mode="disabled")
        elapsed = (time.perf_counter() - start) * 1000
        cpu_ms = (time.process_time() - cpu) * 1000
        trace = turn["agent_trace"]
        if trace["status"] != "done" or any(p["calls"] for p in trace.get("phase_metrics", {}).values()):
            raise ValueError("Expected an offline evidence turn")
        hits = turn["hits"]
        if not 0 < len(hits) <= 6 or visible_groups(turn["answer"], hits, case["groups"], offline._covers)[0] > 4:
            raise ValueError("Invalid candidate or preview count")
        groups = offline._matched_groups(turn["answer"], hits, case["groups"])
        slots = _source_slots(turn, case["groups"])
        if positions.setdefault(case["id"], slots) != slots:
            raise ValueError("Unstable source positions")
        digest = _result_digest(turn)
        if hashes.setdefault(case["id"], digest) != digest:
            raise ValueError(f"Changed ordering, text, score or metadata in {case['id']}")
        samples.append(dict(case=case["id"], repeat=repeat, wall_ms=round(elapsed, 3), cpu_ms=round(cpu_ms, 3),
                            result_sha256=digest))
        return elapsed, groups

    first_ms, first = run(cases[0], 0)
    times, scores = [], {cases[0]["id"]: first}
    for repeat in range(1, repeats + 1):
        for case in cases:
            elapsed, row = run(case, repeat)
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
        "index_peak_rss_mib": index_peak, "peak_rss_mib": _peak_mb(),
        "cold_index_cpu_ms": round(cold_cpu_ms, 1), "first_query_cpu_ms": samples[0]["cpu_ms"],
        # Individual Windows process times can be quantised at 15.625 ms.
        "warm_cpu_total_ms": round(sum(s["cpu_ms"] for s in samples[1:]), 1),
        "warm_total_ms": round(sum(times), 1),
        "result_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        **totals, "by_question": scores, "source_positions": positions,
        "source_totals": {k: sum(row[k] for row in positions.values()) for k in next(iter(positions.values()))},
        **({"timings": samples} if timings else {}),
    }


def _isolated(db, cases, corpus, repeats, timings):
    with TemporaryDirectory() as folder:
        with patch.dict(os.environ, offline._environment(Path(folder)), clear=True), offline._local_network():
            return _measure(db, cases, corpus, repeats, timings=timings)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf-dir", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--alternate-test", type=Path, help="Use test, then dev, then train distractors")
    p.add_argument("--alternate-dev", type=Path)
    p.add_argument("--size", default="all", help="Final number of papers, 25 or more, or all")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--timings", action="store_true", help="Report individual calls and result digests")
    p.add_argument("--isolate-queries", action="store_true", help="Start a fresh process after fixture preparation")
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
            if args.isolate_queries:
                import multiprocessing
                from concurrent.futures import ProcessPoolExecutor

                with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
                    result = pool.submit(_isolated, db, cases, corpus, args.repeats, args.timings).result()
            else:
                result = _measure(db, cases, corpus, args.repeats, timings=args.timings)
            result["isolated_after_preparation"] = args.isolate_queries
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
