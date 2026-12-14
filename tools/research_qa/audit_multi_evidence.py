"""Offline physical-page retrieval checks using separately supplied public PDFs.

The fixture contains page locators, not paper text. There are no downloads or
model calls here. Only the query and (for selected mode) the document paths
reach the retrieval system. The location labels are read only by the scorer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb.agent import verify_answer_citations
from kb.agent.tools import retrieve_evidence
from kb.chunking import chunk_markdown
from kb.store import save_docs_index, write_doc_chunks

FIXTURE = ROOT / "docs" / "multi_evidence_reading_tasks_v1.json"
OPTICS_FIXTURE = FIXTURE.with_name("multi_evidence_optics_tasks_v1.json")
VISION_FIXTURE = FIXTURE.with_name("multi_evidence_vision_tasks_v1.json")
MIXED_COLLECTIONS = {"reading": FIXTURE, "optics": OPTICS_FIXTURE, "vision": VISION_FIXTURE}
COLLECTIONS = {**MIXED_COLLECTIONS, "heldout": FIXTURE.with_name("multi_evidence_cross_domain_v1.json")}


def load_plan(fixture: Path = FIXTURE) -> dict:
    plan = json.loads(fixture.read_text(encoding="utf-8"))
    refs = plan["sources"]
    cases = plan["cases"]
    if len({c["id"] for c in cases}) != len(cases) or not cases:
        raise ValueError("Missing or repeated evaluation task")
    for key, source in refs.items():
        if not re.fullmatch(r"\d{4}\.\d{4,5}", key) or not re.fullmatch("[a-f0-9]{64}", source["sha256"]):
            raise ValueError("Invalid public source identity")
    for case in cases:
        if len(case["groups"]) < 2 or not case["query"].strip() or case["split"] not in ("development", "validation"):
            raise ValueError(case["id"])
        for group in case["groups"]:
            if (len(set(group["terms"])) < 2 or not all(t.strip() for t in group["terms"])
                    or not 1 <= group["page"] <= refs[group["paper"]]["pages"]):
                raise ValueError(case["id"])
    for row in plan["contrasts"]:
        if not 1 <= row["page"] <= refs[row["paper"]]["pages"] or row["original"] == row["changed"]:
            raise ValueError("Invalid contrast")
    return plan


def _pages(path: Path, spec: dict) -> list[str]:
    import fitz

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"PDF differs from the declared edition: {path.name}")
    pages = []
    with fitz.open(stream=data, filetype="pdf") as pdf:
        if len(pdf) != spec["pages"]:
            raise ValueError(f"Physical page count changed: {path.name}")
        for page in pdf:
            blocks = []
            for block in page.get_text("blocks"):
                if block[6] != 0:
                    continue
                value = unicodedata.normalize("NFKC", block[4])
                value = re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", value)
                if value.strip():
                    blocks.append(" ".join(value.split()))
            pages.append("\n\n".join(blocks))
    return pages


def _chunks(pages: list[str], paper: str) -> list[dict]:
    result = []
    for page, text in enumerate(pages, 1):
        rows = chunk_markdown(f"<!-- kb_page: {page} -->\n\n{text}", f"{paper}.md")
        for i, row in enumerate(rows):
            row["id"] = f"{paper}/{page}/{i}"
            row["meta"].update(page_start=page, page_end=page, source_path=f"{paper}.md", chunk_id=row["id"])
            result.append(row)
    return result


def covers(hit: dict, group: dict) -> bool:
    meta = hit.get("meta") or {}
    if meta.get("source_path") != group["paper"] + ".md" or meta.get("page_start") != group["page"]:
        return False
    text = " ".join(str(hit.get("text") or "").casefold().split())
    return all(_contains_term(text, term.casefold()) for term in group["terms"])


def _contains_term(text: str, term: str) -> bool:
    # "40" alone must not match 140, 400 or 0.40. Sentence punctuation
    # following the number still counts as a legitimate boundary.
    prefix = r"(?<!\d)(?<!\d[.,])" if term[0].isdigit() else ""
    suffix = r"(?!\d|[.,]\d)" if term[-1].isdigit() else ""
    if prefix or suffix:
        return re.search(prefix + re.escape(term) + suffix, text) is not None
    return term in text


def _contrast(sentence: str, row: dict) -> tuple[int, int]:
    original = row["original"]
    if original not in sentence or row["changed"] in sentence:
        raise ValueError("Invalid numeric contrast")
    # Do not interpret the paper's own reference numbers as answer citations.
    clean = re.sub(r"\[[\d, –-]+\]", "", sentence).strip().rstrip(".")
    hit = {"text": sentence, "meta": {"source_path": row["paper"] + ".md", "page_start": row["page"]}}
    def support(content: str) -> int:
        report = verify_answer_citations(content + " [1].", [hit])
        if not report.total_claims:
            raise ValueError(f"Contrast did not produce a claim for {row['paper']}")
        return int(report.supported_claims == report.total_claims)
    return support(clean), support(clean.replace(original, row["changed"], 1))


def evaluate(
    pdf_dir: Path, *, split: str = "all", validate_only: bool = False, fixture: Path = FIXTURE,
    show_ranks: bool = False, offline_turns: bool = False,
) -> dict:
    plan = load_plan(fixture)
    cases = [case for case in plan["cases"] if split == "all" or case["split"] == split]
    if not cases:
        raise ValueError(f"No tasks for split {split!r} in {fixture.name}")
    pages = {k: _pages(pdf_dir / f"{k}.pdf", v) for k, v in plan["sources"].items()}
    docs = {k: _chunks(p, k) for k, p in pages.items()}
    errors = []
    for case in cases:
        for i, group in enumerate(case["groups"]):
            if not any(covers(r, group) for r in docs[group["paper"]]):
                errors.append(f"{case['id']} group {i + 1}")
    contrasts = []
    active = {g["paper"] for case in cases for g in case["groups"]}
    for row in plan["contrasts"]:
        if row["paper"] not in active:
            continue
        text = pages[row["paper"]][row["page"] - 1]
        sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n\n", text) if row["locate"] in s and row["original"] in s]
        if len(sentences) != 1:
            errors.append(f"contrast {row['paper']}: {len(sentences)} matches")
        else:
            contrasts.append((sentences[0], row))
    if errors:
        raise ValueError("Unresolved source references: " + ", ".join(errors))
    result = dict(split=split, papers=len(pages), pages=sum(map(len, pages.values())), chunks=sum(map(len, docs.values())),
                  cases=len(cases), groups=sum(len(c["groups"]) for c in cases), contrast_pairs=len(contrasts))
    if validate_only:
        return result
    with TemporaryDirectory(prefix="pi-zaya-reading-tasks-") as tmp:
        db = Path(tmp)
        for key, chunks in docs.items():
            write_doc_chunks(db, key, chunks)
        save_docs_index(db, {k: {"num_chunks": len(chunks), "index_status": "ready"} for k, chunks in docs.items()})
        for scope in ("library", "selected"):
            totals = dict(groups_at_4=0, complete_at_4=0, groups_at_10=0, complete_at_10=0, outside_scope=0)
            for case in cases:
                groups = case["groups"]
                paths = list(dict.fromkeys(group["paper"] + ".md" for group in groups)) if scope == "selected" else None
                hits = retrieve_evidence(case["query"], db_dir=db, top_k=10, source_paths=paths)["hits"]
                if paths:
                    totals["outside_scope"] += sum(h["meta"].get("source_path") not in paths for h in hits)
                ranks = [next((i for i, hit in enumerate(hits[:10], 1) if covers(hit, g)), None) for g in groups]
                if show_ranks:
                    result.setdefault("group_ranks", {}).setdefault(scope, {})[case["id"]] = ranks
                for cutoff in (4, 10):
                    found = sum(rank is not None and rank <= cutoff for rank in ranks)
                    totals[f"groups_at_{cutoff}"] += found
                    totals[f"complete_at_{cutoff}"] += int(found == len(groups))
            result[scope] = totals
            if offline_turns:
                from tools.research_qa.offline_turn_audit import assess_turns

                result.setdefault("offline_turns", {})[scope] = assess_turns(db, cases, scope, covers)
    scores = [_contrast(*args) for args in contrasts]
    result["claim_checks"] = dict(original_supported=sum(s[0] for s in scores), altered_supported=sum(s[1] for s in scores))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", required=True, type=Path)
    parser.add_argument("--split", default="all", choices=("development", "validation", "all"))
    parser.add_argument("--collection", choices=tuple(COLLECTIONS), default="reading")
    parser.add_argument("--ranks", action="store_true", help="Report first hit per group, null if absent from top 10")
    parser.add_argument("--offline-turns", action="store_true", help="Also check visible key-free excerpts and citation slots")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    os.environ.pop("KB_LOCAL_OBSERVABILITY_PATH", None)
    fixture = COLLECTIONS[args.collection]
    result = evaluate(args.pdf_dir, split=args.split, validate_only=args.validate_only,
                      fixture=fixture, show_ranks=args.ranks, offline_turns=args.offline_turns)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
