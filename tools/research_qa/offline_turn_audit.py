"""Measure the source lines visible in key-free replies in an isolated temporary library."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Callable


def _words(value: str) -> list[str]:
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?|[\u4e00-\u9fff]", value.casefold())


def visible_groups(answer: str, hits: list[dict], groups: list[dict], covers: Callable) -> tuple[int, int]:
    """Measure only displayed text with the original bound index. Ignore headings and source names."""
    from kb.evidence_precision import cited_passage

    displayed = []
    for line in answer.splitlines():
        if not line.startswith("- "):
            continue
        bound = re.search(r"\[(\d+)\]\.?\s*$", line)
        if not bound:
            continue
        index = int(bound[1])
        if not 1 <= index <= len(hits):
            raise ValueError("Displayed citation has no matching passage")
        text = line[2:bound.start()].strip()
        if text.startswith(("**", "(page ", "（第 ")):
            text = re.split(r" — |——", text, maxsplit=1)[-1]
        # Display removes in-paper citation numbers, Markdown and clipped
        # sentence boundaries. Every remaining token must still occur in order
        # in this one slot. Never give credit for a match in another candidate.
        available = iter(_words(cited_passage(hits[index - 1])[:900]))
        tokens = _words(text.strip(" .…"))
        if not tokens or not all(t in available for t in tokens):
            raise ValueError(f"Displayed text does not match bound citation {index}")
        displayed.append({**hits[index - 1], "text": text})
    return len(displayed), sum(any(covers(h, g) for h in displayed) for g in groups)


def assess_turns(db: Path, cases: list[dict], scope: str, covers: Callable) -> dict:
    from api.routers.chat import _build_local_evidence_system_a_plan
    from kb.agent.runner import run_research_agent
    from kb.evidence_precision import cited_passage

    totals: Counter = Counter(questions=0, slots=0, visible=0, visible_groups=0, complete=0, no_hits=0)
    for case in cases:
        paths = list(dict.fromkeys(group["paper"] + ".md" for group in case["groups"]))
        options = {"query_scope": "library"}
        if scope == "selected":
            if len(paths) == 1:
                options = {"query_scope": "current_paper", "current_source_path": paths[0]}
            else:
                options = {"query_scope": "basket",
                           "selected_research_context": {"items": [{"sourcePath": p} for p in paths]}}
        result = run_research_agent(
            case["query"], db_dir=db, settings=None, top_k=10, external_supplement_mode="disabled", **options,
        )
        trace = result["agent_trace"]
        if trace.get("status") != "done" or any(s["calls"] for s in trace.get("phase_metrics", {}).values()):
            raise ValueError(f"Unexpected offline turn status or provider call for {case['id']}")
        hits, plan, _ = _build_local_evidence_system_a_plan(result["hits"])
        slots = plan.get("slots") or []
        if len(hits) != len(slots):
            raise ValueError("A candidate lacks a citation slot")
        for index, (hit, slot) in enumerate(zip(hits, slots), 1):
            meta = hit["meta"]
            if (slot["candidate_hits"] != [index] or slot["evidence_quote"] != cited_passage(hit)[:900]
                    or any(slot.get(k) != meta.get(k) for k in ("source_path", "page_start", "page_end"))
                    or (scope == "selected" and meta["source_path"] not in paths)):
                raise ValueError(f"Source or quote mismatch for {case['id']} at {index}")
        shown, matched = visible_groups(result["answer"], hits, case["groups"], covers)
        if hits and not shown:
            raise ValueError(f"No visible source excerpts for {case['id']}")
        totals.update(questions=1, slots=len(slots), visible=shown, visible_groups=matched,
                      complete=int(matched == len(case["groups"])), no_hits=int(not hits))
    return dict(totals)
