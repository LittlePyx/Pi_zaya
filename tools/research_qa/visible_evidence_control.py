"""Shared offline checks for the candidate, the preview and the actual cited bullet."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from tools.research_qa.offline_turn_audit import _without_label


@dataclass(frozen=True)
class LocalTurn:
    hits: list[dict]
    # Zero-based offsets into hits. A repeated paragraph may have two independent slots.
    displayed: dict[int, str]

    @classmethod
    def read(cls, result: dict, source: str) -> LocalTurn:
        turn = cls.read_library(result)
        if any(h["meta"]["source_path"] != source for h in turn.hits):
            raise ValueError("Source or candidate limit violated")
        return turn

    @classmethod
    def read_library(cls, result: dict) -> LocalTurn:
        hits, trace = result["hits"], result["agent_trace"]
        if trace["status"] != "done" or any(r["calls"] for r in trace.get("phase_metrics", {}).values()):
            raise ValueError("Unexpected status or external call")
        if len(hits) > 6:
            raise ValueError("Source or candidate limit violated")
        displayed = {}
        for line in result["answer"].splitlines():
            if not line.startswith("- "):
                continue
            bound = re.search(r" \[(\d+)\]\.$", line)
            if not bound:
                raise ValueError("Unbound evidence bullet")
            i = int(bound[1]) - 1
            if not 0 <= i < len(hits) or i in displayed or len(displayed) >= 4:
                raise ValueError("Invalid citation or display budget exceeded")
            displayed[i] = _without_label(line[2:bound.start()], hits[i]).strip()
        return cls(hits, displayed)

    def paragraph_scores(self, goals: list[set[str]]) -> dict:
        # The outer ID comes from the current store. Only the source ID
        # survives re-indexing and refers to the annotated paragraph.
        source_ids = [h["meta"]["chunk_id"] for h in self.hits]
        visible = {source_ids[i] for i in self.displayed}
        return {"found": [int(not ids.isdisjoint(source_ids)) for ids in goals],
                "shown": [int(not ids.isdisjoint(visible)) for ids in goals]}


def ask(db: Path, paper: str, prompt: str) -> LocalTurn:
    from kb.agent.runner import run_research_agent

    source = paper + ".md"
    result = run_research_agent(
        prompt, db_dir=db, settings=None, top_k=6, external_supplement_mode="disabled",
        query_scope="current_paper", current_source_path=source,
    )
    return LocalTurn.read(result, source)


def visible_fragments(text: str) -> list[str]:
    """Never match across an elision, even if both ends are on the same page."""
    return [" ".join(piece.split()) for piece in re.split(r"\[(?:…|\.{3})\]|…", text) if piece.strip()]


def sentence_goals(rows: list[dict], questions: list[dict], pair: list[tuple]) -> list[dict[str, set[str]]]:
    """Require a direct, case-sensitive match inside the same annotator's evidence."""
    paragraphs = {r["id"]: r["text"] for r in rows}
    answers = {q["question_id"]: q["answers"] for q in questions}
    goals = []
    for uid, _, targets in pair:
        goal = {}
        for item in answers[uid]:
            answer = item["answer"]
            evidence = {" ".join(p.split()) for p in answer["evidence"] if p}
            lines = {" ".join(s.split()) for s in answer.get("highlighted_evidence") or () if s}
            for target in targets:
                paragraph = paragraphs[target]
                if paragraph in evidence:
                    for line in lines:
                        if len(line) >= 40 and line in paragraph:
                            goal.setdefault(target, set()).add(line)
        goals.append(goal)
    return goals


def _contains(text: str, targets: set[str]) -> bool:
    return any(s in piece or (s.endswith(".") and piece.endswith(s[:-1].rstrip()))
               for piece in visible_fragments(text) for s in targets)


def sentence_scores(turn: LocalTurn, goals: list[dict[str, set[str]]]) -> dict:
    from kb.agent.tools import _extract_readable_evidence_sentence

    previews = {i: _extract_readable_evidence_sentence(hit) for i, hit in enumerate(turn.hits)}
    ids = [h["meta"]["chunk_id"] for h in turn.hits]
    result = {"eligible": [int(bool(g)) for g in goals],
              "found": [int(not g.keys().isdisjoint(ids)) for g in goals]}
    for metric, windows in (("preview", previews), ("shown", turn.displayed)):
        result[metric] = [int(any(ids[i] in g and _contains(text, g[ids[i]]) for i, text in windows.items()))
                          for g in goals]
    return result
