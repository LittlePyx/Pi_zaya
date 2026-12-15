"""Offline retrieval controls for PeerQA passages and QASA original page anchors.

Use the immutable inputs listed in docs/BATCH_26_EVALUATION_PROTOCOL_20261216.md.
No paper, paragraph, user prompt, target text or dataset answer is emitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa.audit_default_local_turns import _environment, _local_network
from tools.research_qa.unseen_page_anchors import page_scores
from tools.research_qa.unseen_question_sources import Paper, Question, load_peerqa, load_qasa
from tools.research_qa.visible_evidence_control import LocalTurn, ask


def _digest(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def first_pair(questions: list[Question]) -> list[Question]:
    for a, b in combinations(sorted(questions, key=lambda q: q.uid), 2):
        if (a.prompt != b.prompt and a.locations and b.locations and a.locations.isdisjoint(b.locations)):
            return [a, b]
    return []


def _score(turn: LocalTurn, paper: str, question: Question) -> dict[str, int]:
    if question.anchors:
        return page_scores(turn, paper + ".md", question.anchors)
    return {k: v[0] for k, v in turn.paragraph_scores([question.paragraphs]).items()}


def _evaluate_paper(db: Path, paper: Paper, pair: list[Question]) -> dict:
    from kb.retriever_cache import clear_retriever_cache
    from kb.store import save_docs_index, write_doc_chunks

    name = paper.name
    write_doc_chunks(db, name, paper.rows)
    save_docs_index(db, {name: {"num_chunks": len(paper.rows), "index_status": "ready"}})
    try:
        # Never pass a target to the product. Each single prompt is asked once.
        solo = {q.uid: _score(ask(db, name, q.prompt), name, q) for q in paper.questions}
        result = {"all": solo}
        if pair:
            prompt = " ".join(q.prompt if q.prompt.endswith("?") else q.prompt + "?" for q in pair)
            turn = ask(db, name, prompt)
            result["paired"] = {q.uid: _score(turn, name, q) for q in pair}
            result["single"] = {q.uid: solo[q.uid] for q in pair}
        return result
    finally:
        clear_retriever_cache()


def _summarize(details: dict) -> dict:
    summary = {}
    for mode in ("all", "single", "paired"):
        groups = [row[mode] for row in details.values() if row.get(mode)]
        if groups:
            fields = next(iter(groups[0].values()))
            summary[mode] = {}
            for field in fields:
                counts = [sum(score[field] for score in group.values()) for group in groups]
                result = {"groups": sum(counts)}
                if mode != "all":
                    result["both"] = counts.count(2)
                summary[mode][field] = result
    return summary


def evaluate(papers: Iterable[Paper], root: Path, *, register_only: bool, second_pair: bool = False) -> dict:
    sources, selection, details, pairs = {}, {}, {}, {}
    chunks = questions = 0
    for paper in papers:
        name = paper.name
        if (not name or name in sources or Path(name).name != name or name in {".", ".."}
                or not paper.rows or len({q.uid for q in paper.questions}) != len(paper.questions)
                or any(not q.locations for q in paper.questions)):
            raise ValueError("Missing, repeated or unsafe source or question")
        pair = first_pair(paper.questions)
        if second_pair:
            used = {q.prompt for q in pair}
            pair = first_pair([q for q in paper.questions if q.prompt not in used])
            # The primary run already covers every single. For this comparison
            # only replay the two new prompts, separately and together.
            paper = Paper(name, paper.rows, pair)
        sources[name] = _digest([(r["id"], r["text"], r["meta"].get("page_start")) for r in paper.rows])
        chunks += len(paper.rows)
        questions += len(paper.questions)
        if pair:
            pairs[name] = [q.uid for q in pair]
        selection[name] = [(q.uid, _digest(q.prompt), sorted(q.paragraphs),
                            {page: _digest(sorted(grams)) for page, grams in q.anchors.items()})
                           for q in paper.questions]
        if not register_only and paper.questions:
            details[name] = _evaluate_paper(root / name, paper, pair)
    return {"papers": len(sources), "eligible_papers": sum(bool(qs) for qs in selection.values()),
            "chunks": chunks, "questions": questions, "pairs": len(pairs),
            "corpus_sha256": _digest(sources), "selection_sha256": _digest([selection, pairs]),
            "pair_ids": pairs, "results": _summarize(details), "details": details}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("peerqa", "qasa"))
    parser.add_argument("corpus", type=Path, help="PeerQA parquet directory or QASA JSON")
    parser.add_argument("--pdf-dir", type=Path)
    parser.add_argument("--second-pair", action="store_true", help="Remove both original prompts before pairing again")
    parser.add_argument("--register-only", action="store_true", help="Build the manifest without asking questions")
    args = parser.parse_args()
    if (args.dataset == "qasa") != bool(args.pdf_dir):
        parser.error("--pdf-dir is required only for QASA")
    exclusions = Counter()
    with TemporaryDirectory(prefix="pi-zaya-control-") as temp:
        root = Path(temp).resolve()
        with patch.dict(os.environ, _environment(root), clear=True), _local_network():
            papers = (load_peerqa(args.corpus) if args.dataset == "peerqa"
                      else load_qasa(args.corpus, args.pdf_dir, exclusions))
            result = evaluate(papers, root, register_only=args.register_only, second_pair=args.second_pair)
            if args.second_pair:
                result["second_pair"] = True
    print(json.dumps({"dataset": args.dataset, "excluded": exclusions, **result}, indent=2))


if __name__ == "__main__":
    main()
