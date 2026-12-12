"""Offline regression probes. Only aggregates are returned, never local paper text or paths."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb.agent.claim_review import verify_answer_citations
from kb.agent.runner import run_research_agent
from kb.agent.verifier import verify_answer_citations as lexical_control
from kb.chunking import _parse_blocks
from kb.claim_entailment_benchmark import evaluate_binary_claim_support
from kb.converter.prose_fidelity import _PAGE, repair_prose_fidelity
from kb.evidence_precision import cited_passage
from kb.product_query_policy import search_hits_with_fallback
from kb.retrieval_terms import literal_term_pattern, read_terms, save_terms
from kb.retrieval_source_scope import source_path_key
from kb.retriever_cache import get_cached_retriever
from kb.store import load_all_chunks, load_docs_index, save_docs_index, write_doc_chunks

# Deliberately configured bilingual pairs, not held-out questions. Score only
# pairs whose English form exists literally in the input, and report coverage.
PAIRS = (
    ("猝灭电路", "quenching circuit"), ("暗计数率", "dark count rate"),
    ("时间抖动", "timing jitter"), ("后脉冲", "afterpulsing"),
    ("波前整形", "wavefront shaping"), ("相位恢复", "phase retrieval"),
    ("散斑图案", "speckle pattern"), ("点扩散函数", "point spread function"),
    ("单光子雪崩二极管", "single-photon avalanche diode"), ("电致发光", "electroluminescence"),
    ("重复频率", "repetition rate"), ("卷积神经网络", "convolutional neural network"),
)


def claim_probe() -> dict:
    fixture = json.loads((ROOT / "docs/claim_entailment_eval_v1.json").read_text(encoding="utf-8"))
    report = {}
    for name, verify in (("lexical_control", lexical_control), ("with_review", verify_answer_citations)):
        scores = evaluate_binary_claim_support(fixture, verify)
        report[name] = {k: v for k, v in scores.items() if k != "cases"}
    return report


def source_probe(db_dir: Path) -> dict:
    """Repair in memory only. Ignore indexed Markdown outside the supplied root."""
    root = db_dir.resolve()
    docs = load_docs_index(root)
    out = dict(index_entries=len(docs), read=0, skipped=0, markers=0, marker_drift=0, non_idempotent=0,
               joins=0, punctuation_flags=0, longest_join_chars=0)
    for rec in docs.values():
        try:
            path = Path(rec["path"])
            if not path.is_absolute():
                path = (root / path) if (root / path).is_file() else path
            path = path.resolve()
            if not path.is_relative_to(root) or path.suffix.lower() != ".md":
                out["skipped"] += 1
                continue
            raw = path.read_text(encoding="utf-8")
        except (KeyError, OSError, ValueError, TypeError, RuntimeError):
            out["skipped"] += 1
            continue
        result, _ = repair_prose_fidelity(raw)
        out["read"] += 1
        out["markers"] += len(_PAGE.findall(raw))
        out["marker_drift"] += int(_PAGE.findall(raw) != _PAGE.findall(result))
        out["non_idempotent"] += int(repair_prose_fidelity(result)[0] != result)
        for block in _parse_blocks(result):
            if block.end_page:
                out["joins"] += 1
                out["punctuation_flags"] += int(bool(re.search(r"[!?.]\s+[A-Z]", block.text)))
                out["longest_join_chars"] = max(out["longest_join_chars"], len(block.text))
    return out


def _bound_sources(result: dict, phrase: str) -> set[str]:
    sources = set()
    hits = result.get("hits") or []
    for line in result.get("answer", "").splitlines():
        if phrase not in line.casefold():
            continue
        for num in re.findall(r"\[(\d+)\]", line):
            if 1 <= int(num) <= len(hits):
                hit = hits[int(num) - 1]
                quote = cited_passage(hit)
                if phrase in quote.casefold() and quote in hit["text"]:
                    source = source_path_key((hit.get("meta") or {}).get("source_path"))
                    if source:
                        sources.add(source)
    return sources


def _basket_probe(scratch: Path, rows: list[dict], eligible: list[tuple[str, str]]) -> dict:
    """Stress the four-paper display budget with known-positive papers only."""
    counts = dict(baskets=0, target_sources=0, cited_target_sources=0, complete_baskets=0,
                  out_of_scope_hits=0, agent_errors=0)
    for query, phrase in eligible:
        targets = list(dict.fromkeys(
            str(row["meta"]["source_path"]) for row in rows
            if (row.get("meta") or {}).get("source_path") and row["meta"].get("evidence_ready") is not False
            and phrase in str(row.get("text") or "").casefold()
        ))[:4]
        if len(targets) < 2:
            continue
        expected = {source_path_key(path) for path in targets}
        selection = {"items": [{"sourcePath": path} for path in targets]}
        result = run_research_agent(query, db_dir=scratch, top_k=6, settings=None,
                                    query_scope="basket", selected_research_context=selection)
        cited = _bound_sources(result, phrase)
        counts["baskets"] += 1
        counts["target_sources"] += len(expected)
        counts["cited_target_sources"] += len(expected & cited)
        counts["complete_baskets"] += int(cited == expected)
        counts["out_of_scope_hits"] += sum(
            source_path_key((hit.get("meta") or {}).get("source_path")) not in expected for hit in result["hits"]
        )
        counts["agent_errors"] += int(bool(result["agent_trace"].get("errors")))
    return counts


def _missing_phrase_probe(scratch: Path, rows: list[dict], eligible: list[tuple[str, str]]) -> dict:
    """Challenge exact lookups with papers missing both terms but sharing component words."""
    papers: dict[str, list[str]] = {}
    for row in rows:
        path = (row.get("meta") or {}).get("source_path")
        if path:
            papers.setdefault(path, []).append(str(row.get("text") or ""))
    bodies = {key: "\n".join(texts).casefold() for key, texts in papers.items()}
    report = {}
    for scope, size in (("current_paper", 1), ("basket", 4)):
        counts = dict(cases=0, with_citations=0, with_hits=0, out_of_scope_hits=0, agent_errors=0)
        for query, phrase in eligible:
            pattern = literal_term_pattern(phrase, passage=True)
            candidates = [key for key, body in bodies.items() if query not in body and not pattern.search(body)]
            candidates.sort(key=lambda key: -sum(word in bodies[key] for word in phrase.split()))
            targets = candidates[:size]
            if len(targets) < size:
                continue
            kwargs = ({"current_source_path": targets[0]} if size == 1 else
                      {"selected_research_context": {"items": [{"sourcePath": path} for path in targets]}})
            result = run_research_agent(query, db_dir=scratch, top_k=6, settings=None, query_scope=scope, **kwargs)
            counts["cases"] += 1
            counts["with_hits"] += int(bool(result["hits"]))
            counts["with_citations"] += int(bool(re.search(r"\[\d+\]", result["answer"])))
            counts["out_of_scope_hits"] += sum(
                (hit.get("meta") or {}).get("source_path") not in targets for hit in result["hits"]
            )
            counts["agent_errors"] += int(bool(result["agent_trace"].get("errors")))
        report[scope] = counts
    return report


def terminology_probe(db_dir: Path) -> dict:
    """Use published chunks, with a separate disposable index for both arms."""
    rows = load_all_chunks(db_dir)
    eligible = [(cn, en) for cn, en in PAIRS if any(en in str(row.get("text") or "").casefold() for row in rows)]
    report = {"indexed_chunks": len(rows), "configured_pairs": len(PAIRS), "eligible_pairs": len(eligible)}
    if not eligible:
        return report
    with TemporaryDirectory(prefix="pi-zaya-audit-") as folder:
        scratch = Path(folder)
        write_doc_chunks(scratch, "audit", rows)
        save_docs_index(scratch, {"audit": {"num_chunks": len(rows), "index_status": "ready"}})
        retriever, _, _ = get_cached_retriever(scratch)
        settings = SimpleNamespace(db_dir=scratch, api_key=None, text_api_key=None)
        for name in ("built_in", "with_glossary"):
            if name == "with_glossary":
                save_terms(scratch, [list(row) for row in PAIRS], read_terms(scratch)["revision"])
            counts = dict(top1=0, top4=0, top10=0, answer_has_phrase=0, answer_with_bound_phrase=0, agent_errors=0)
            for query, phrase in eligible:
                hits = search_hits_with_fallback(
                    query, retriever, 10, settings, allow_translate=True, allow_expand=False, whole_library=True,
                )[0]
                for k in (1, 4, 10):
                    counts[f"top{k}"] += int(any(phrase in h["text"].casefold() for h in hits[:k]))
                result = run_research_agent(query, db_dir=scratch, top_k=6, settings=None, query_scope="library")
                counts["agent_errors"] += int(bool(result["agent_trace"].get("errors")))
                counts["answer_has_phrase"] += int(phrase in result["answer"].casefold())
                counts["answer_with_bound_phrase"] += int(bool(_bound_sources(result, phrase)))
            report[name] = counts
        report["glossary_baskets"] = _basket_probe(scratch, rows, eligible)
        report["missing_glossary_phrases"] = _missing_phrase_probe(scratch, rows, eligible)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-dir", type=Path, help="Also read a local index for in-memory source and glossary probes.")
    args = parser.parse_args()
    os.environ.pop("KB_LOCAL_OBSERVABILITY_PATH", None)
    report = {"claim_regression": claim_probe()}
    if args.db_dir is not None:
        if not (args.db_dir / "docs.json").is_file():
            parser.error("the supplied directory must contain docs.json")
        report["source_regression"] = source_probe(args.db_dir)
        report["configured_term_regression"] = terminology_probe(args.db_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
