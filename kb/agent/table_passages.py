"""Bind a structured search hit to an original row and a separate prose occurrence."""
from __future__ import annotations

import re
from collections import defaultdict

from kb.evidence_questions import _words
from kb.evidence_tables import TableRow, joint_table_request, page_key, prose_mentions, table_rows
from kb.table_index import _split_markdown_row


def _named(prompt: str, value: str) -> bool:
    return bool(value and re.search(
        r"(?<![A-Za-z0-9-])" + re.escape(value) + r"(?![A-Za-z0-9-])", prompt, re.I,
    ))


def _rank_row(row: TableRow, meta: dict, prompt: str, keywords: set[str]) -> tuple[int, int]:
    names = meta["table_row_label"].split(" / ")
    subject = re.sub(r"\s*\[\d+(?:[ ,–-]+\d+)*\]$", "", names[0]).strip()
    if not _named(prompt, subject):
        return 0, 0
    # Discriminate rows that share the same model but report different settings.
    named = 1 + sum(_named(prompt, name) for name in names[1:])
    cells = _split_markdown_row(row.row)
    overlap = keywords.intersection(_words(" ".join(cells[:len(names)]))) - {"training", "data", "model"}
    return named, len(overlap)


def bind_table_passages(query: str, hits: list[dict]) -> list[dict]:
    """Use only the current scoped BM25 pool. Synthetic search strings are never quoted here."""
    label = joint_table_request(query)
    if not label:
        return hits
    prompt = re.split(r"(?im)^QUERY SCOPE:", query[:1600], maxsplit=1)[0]
    keywords = set(_words(prompt))
    blocks = defaultdict(dict)
    passages = defaultdict(list)
    structured = []
    ordinary = []
    for hit in hits[:160]:
        meta = hit.get("meta") or {}
        key = page_key(hit)
        if meta.get("structured_kind") in {"table_metric", "table_row"}:
            if key and meta.get("structured_kind") == "table_row":
                structured.append((key, hit))
            continue
        ordinary.append(hit)
        if not key or meta.get("structured_kind") or meta.get("citation_plan_evidence_quote"):
            continue
        text = str(hit.get("text") or "")
        for row in table_rows(text, label):
            blocks[key].setdefault(row, text)
        for sentence in prose_mentions(text, label):
            passages[key].append((len(keywords.intersection(_words(sentence))), hit, sentence))

    rows = defaultdict(list)
    for key, hit in structured:
        meta = hit["meta"]
        matches = [row for row in blocks[key] if row.matches(meta)]
        if len(matches) != 1:
            continue
        row = matches[0]
        rank = _rank_row(row, meta, prompt, keywords)
        if not any(rank):
            continue
        rows[key].append((rank, row, hit))

    selected = []
    paired = set()
    for key, candidates in rows.items():
        if len({h["meta"]["table_block_id"] for _, _, h in candidates}) != 1:
            continue
        best = max(rank for rank, _, _ in candidates)
        leaders = [(row, h) for rank, row, h in candidates if rank == best]
        if len(leaders) > 2:
            continue
        # Keep the structured occurrence ID, original score and block. Replace
        # its generated search text with the literal same-page source snapshot.
        for row, hit in leaders:
            selected.append({**hit, "text": blocks[key][row], "meta": {
                **hit["meta"], "citation_plan_evidence_quote": row.row, "local_table_row": True,
            }})
        if passages.get(key):
            _, hit, sentence = max(passages[key], key=lambda x: x[0])
            paired.add(id(hit))
            selected.append({**hit, "meta": {
                **hit["meta"], "citation_plan_evidence_quote": sentence, "local_table_prose": label,
            }})
    return [*selected, *(h for h in ordinary if id(h) not in paired)]


def prioritize_table_pairs(query: str, hits: list[dict], selected: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
    """Keep linked evidence visible without expanding the four-excerpt budget."""
    label = joint_table_request(query)
    if not label or len(selected) < 2:
        return selected
    bound = [(i, h) for i, h in enumerate(hits, 1) if (h.get("meta") or {}).get("local_table_row")
             or (h.get("meta") or {}).get("local_table_prose") == label]
    if not bound:
        return selected
    visible = {i for i, _ in bound}
    return [*bound, *(item for item in selected if item[0] not in visible)][:len(selected)]
