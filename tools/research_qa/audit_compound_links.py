"""Replay the registered three-part turns through the local answer render contract.

This checks link integrity independently of question relevance. It never changes
the registered scores or emits query, paper or answer text.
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

from tools.research_qa.audit_compound_pages import DIGEST, FIXTURE
from tools.research_qa.audit_default_local_turns import _environment, _local_network
from tools.research_qa.visible_evidence_control import LocalTurn


def validate_links(turn: LocalTurn, packet: dict) -> None:
    """One link per visible occurrence, including different pages of one paper."""
    body, cards = packet["rendered_body"], packet["cite_details"]
    if (body.count("](#kb-cite-local-") != len(turn.displayed) or len(cards) != len(turn.displayed)
            or len({c["anchor"] for c in cards}) != len(cards)):
        raise ValueError("Unexpected link count or duplicate anchor")
    for i, visible in turn.displayed.items():
        meta = turn.hits[i]["meta"]
        bound = [c for c in cards if c["answer_hit_num"] == i + 1 and c["source_path"] == meta["source_path"]
                 and c["page_start"] == meta["page_start"] and c["page_end"] == meta["page_end"]]
        if len(bound) != 1 or not visible:
            raise ValueError("Missing or ambiguous source binding")
        marker = f"](#{bound[0]['anchor']})"
        lines = [line for line in body.splitlines() if marker in line]
        if len(lines) != 1 or visible not in lines[0].split(marker)[0]:
            raise ValueError("The cited sentence changed during rendering")


def _replay(db: Path, paper: str, prompt: str) -> Counter:
    from api.chat_render import enrich_messages_with_reference_render
    from api.local_evidence_render import build_local_evidence_system_a_plan
    from kb.agent.printed_references import preserves_numbers
    from kb.agent.runner import run_research_agent

    source = paper + ".md"
    result = run_research_agent(
        prompt, db_dir=db, settings=None, top_k=6, external_supplement_mode="disabled",
        query_scope="current_paper", current_source_path=source,
    )
    turn = LocalTurn.read(result, source)
    if not turn.displayed:
        return Counter(turns=1, empty=1)
    hits, plan, paths = build_local_evidence_system_a_plan(turn.hits)
    user = {"id": 1, "role": "user", "content": prompt}
    answer = {"id": 2, "role": "assistant", "content": result["answer"], "meta": {
        "local_evidence_only": True, "refs_user_msg_id": 1, "canonical_hit_paths": paths,
        "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
    }}
    _, record = enrich_messages_with_reference_render(
        [user, answer], {1: {"hits": hits, "prompt": prompt}}, conv_id="offline", render_packet_only=True,
    )
    validate_links(turn, record["meta"]["paper_guide_contracts"]["render_packet"])
    return Counter(turns=1, links=len(turn.displayed),
                   printed=sum(preserves_numbers(turn.hits[i]) for i in turn.displayed))


def replay(pdfs: Path, root: Path, split: str) -> Counter:
    from kb.retriever_cache import clear_retriever_cache
    from kb.store import save_docs_index, write_doc_chunks
    from tools.research_qa.audit_multi_evidence import _chunks, _pages

    data = FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("The registered questions changed")
    totals = Counter()
    for paper, spec in json.loads(data).items():
        if not paper.startswith(split):
            continue
        db = root / paper
        rows = _chunks(_pages(pdfs / f"{paper}.pdf", spec), paper)
        write_doc_chunks(db, paper, rows)
        save_docs_index(db, {paper: {"num_chunks": len(rows), "index_status": "ready"}})
        try:
            for lang, separator in (("en", " "), ("zh", "")):
                prompt = separator.join(q[lang] for q in spec["questions"])
                totals.update(_replay(db, paper, prompt))
        finally:
            clear_retriever_cache()
    if totals["turns"] != 36 or not totals["links"] or totals["empty"]:
        raise ValueError(f"Incomplete replay: {dict(totals)}")
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", type=Path)
    parser.add_argument("--split", choices=("a", "b"), required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="pi-zaya-compound-links-") as temp:
        root = Path(temp).resolve()
        with patch.dict(os.environ, _environment(root), clear=True), _local_network():
            result = replay(args.pdfs.resolve(), root, args.split)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
