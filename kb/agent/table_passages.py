"""Bind a structured search hit to an original row and a separate prose occurrence."""
from __future__ import annotations

import re
from collections import defaultdict

from kb.evidence_questions import QuestionPart, _words, question_parts
from kb.evidence_tables import (
    TableRow, implicit_table_query, joint_table_request, page_key, prose_mentions, table_request, table_rows,
)
from kb.table_index import _split_markdown_row


def _named(prompt: str, value: str) -> bool:
    return bool(value and re.search(
        r"(?<![A-Za-z0-9-])" + re.escape(value) + r"(?![A-Za-z0-9-])", prompt, re.I,
    ))


def _listed_conditions(subject: str, cells: list[str], prompt: str) -> int:
    """Recognize a complete named list, never assign one of its values to a subquestion."""
    label = re.fullmatch(r"([\w-]+(?:\s+[\w-]+){0,7})\s+\(([^()]{3,240})\)", subject)
    if not label or len(cells) != 2:
        return 0
    name, listed = label.groups()
    if not (_named(prompt, name) or (name[-1:].isascii() and _named(prompt, name + "s"))):
        return 0
    conditions = [x.strip() for x in listed.split("/")]
    values = [x.strip() for x in cells[1].split("/")]
    if not 2 <= len(conditions) <= 6 or len(conditions) != len(values):
        return 0
    if not all(re.fullmatch(r"[+−-]?\d+(?:\.\d+)?(?:\s*×\s*\$10\^\{[+-]?\d{1,3}\}\$)?%?", v) for v in values):
        return 0
    names, symbols = [], set()
    for index, condition in enumerate(conditions, 1):
        # An optional printed index (e.g. p_1, p_2) must agree with the
        # position. Leave ranges, unmatched fields and mixed symbols alone.
        marker = re.search(r"\s+([A-Za-zα-ω])\s*\$\{\}_\{(\d+)\}\$$", condition)
        if marker and marker[2] != str(index):
            return 0
        symbols.add(marker[1] if marker else "")
        term = condition[:marker.start()] if marker else condition
        if (not re.fullmatch(r"[\w-]+(?:\s+[\w-]+){0,6}", term) or not _named(prompt, term)
                or any(_named(other, term) or _named(term, other) for other in [name, *names])):
            return 0
        names.append(term)
    return len(names) if len(symbols) == 1 else 0


def _rank_row(row: TableRow, meta: dict, prompt: str, keywords: set[str]) -> tuple[int, int]:
    names = meta["table_row_label"].split(" / ")
    subject = re.sub(r"\s*\[\d+(?:[ ,–-]+\d+)*\]$", "", names[0]).strip()
    cells = _split_markdown_row(row.row)
    if not _named(prompt, subject):
        return 0, _listed_conditions(subject, cells, prompt) if len(names) == 1 else 0
    # Discriminate rows that share the same model but report different settings.
    named = 1 + sum(_named(prompt, name) for name in names[1:])
    overlap = keywords.intersection(_words(" ".join(cells[:len(names)]))) - {"training", "data", "model"}
    return named, len(overlap)


_COMPOUND = re.compile(r"(?<![\w-])[A-Za-z0-9α-ωΑ-Ω]+(?:-[A-Za-z0-9α-ωΑ-Ω]+)+(?![\w-])")


def _comparison_context(
    parts: list[QuestionPart], key: tuple[str, str], row: TableRow, text: str, ordinary: list[dict], mentions: list,
) -> list[dict]:
    """A named setting in the caption and an explanation of a requested column are separate evidence."""
    follow = parts[-1]
    if follow.names or not re.search(r"\b(?:their|both|each|respective)\b|两者|二者|各自", follow.text, re.I):
        return ordinary
    subject = set(_words(row.caption)) & {name for p in parts[:-1] for name in p.names}
    columns = set(_words(row.header)) - {"name", "method", "model", "data", "test"}
    # A plural in the question can refer to a singular column heading.
    aliases = set(_words(" ".join(w[:-1] + "ies" for w in columns if w.endswith("y"))))
    if "param" in columns:
        aliases.add("parameter")
    if not subject or not follow.keywords.intersection(columns | aliases):
        return ordinary
    columns &= {term for part in parts for term in part.keywords}
    if not columns:
        return ordinary
    explanations = [(h, sentence) for _, h, sentence in mentions if columns.intersection(_words(sentence))
                    and not h["meta"].get("local_evidence_excerpt")]
    if len(explanations) != 1:
        return ordinary
    hit, sentence = explanations[0]
    paired = [{**hit, "meta": {**hit["meta"], "citation_plan_evidence_quote": sentence, "local_table_prose": row.label}}]
    excluded = {id(hit)}
    captions = [h for h in ordinary if h is not hit and page_key(h) == key and h.get("text") == text
                and not any(h["meta"].get(k) for k in ("citation_plan_evidence_quote", "local_evidence_excerpt", "structured_kind"))]
    if len(captions) == 1 and (literal := row.caption_literal(text)):
        caption = captions[0]
        excluded.add(id(caption))
        paired.append({**caption, "meta": {**caption["meta"], "citation_plan_evidence_quote": literal,
                                          "local_table_caption": row.label}})
    return [*paired, *(h for h in ordinary if id(h) not in excluded)]


def _metric_rows(prompt: str, blocks: dict, structured: list, ordinary: list[dict], passages: dict) -> list[dict]:
    """Compare explicitly named rows, keeping printed units and column order."""
    parts = question_parts(prompt)
    questions = [(set(_words(p.text)), p.text) for p in parts]
    comparing = re.search(r"\b(?:compare|versus|vs|both|respective)\b|比较|分别|各是|两者", prompt, re.I)
    by_page = defaultdict(list)
    for key, hit in structured:
        meta = hit["meta"]
        # "Time(s)/epoch" matches "times per epoch"; punctuation and units
        # are left untouched in the actual quote.
        subject = str(meta.get("table_row_label") or "")
        label = re.sub(r"\([^()]*\)", " ", subject)
        # Tokenization drops single-letter prefixes and suffixes. A
        # shared suffix alone must not create a second matching table.
        compounds = _COMPOUND.findall(label)
        terms = set(_words(label))
        indices = [i for i, (words, text) in enumerate(questions)
                   if terms and terms <= words and all(_named(text, name) for name in compounds)]
        if len(indices) != 1:
            continue
        matches = [row for row in blocks[key] if row.matches(meta)]
        part = (indices[0], subject if comparing and _named(prompt, subject) else "")
        by_page[key].append((part, hit, matches))
    paired = [k for k, group in by_page.items() if len({n for n, _, _ in group}) >= 2]
    if len(paired) != 1:
        return ordinary
    key = paired[0]
    group = by_page[key]
    if (len(group) != 2 or any(len(matches) != 1 for _, _, matches in group)
            or len({h["meta"]["table_block_id"] for _, h, _ in group}) != 1):
        return ordinary
    bound = []
    for _, hit, matches in sorted(group, key=lambda r: r[2][0].index):
        row = matches[0]
        text = blocks[key][row]
        quote = row.literal(text, include_header=True)
        bound.append({**hit, "text": text, "meta": {
            **hit["meta"], "citation_plan_evidence_quote": quote or row.row,
            "local_table_row": True, "local_table_header": bool(quote),
        }})
    (j, name), (other, second) = (part for part, _, _ in group)
    # Both names must occur in a single comparison. A preceding table
    # label can be its own clause, but not a third, independent question.
    if (j == other and name and second and len(parts) == j + 2 and passages.get(key)
            and (not j or j == 1 and (pos := prompt.find(parts[j].text)) > 0
                 and not re.search(r"[?？;；]", prompt[:pos]))
            and bound[0]["text"] == bound[1]["text"]):
        row = group[0][2][0]
        ordinary = _comparison_context(parts, key, row, bound[0]["text"], ordinary, passages[key])
    return [*bound, *ordinary]


def _implicit_rows(hits: list[dict]) -> list[dict]:
    """A compound question can retrieve a generated table index without naming a table.

    Preserve the candidate order. Only the original page can supply a quotation.
    A metric series combines several rows and cannot be quoted as one passage.
    """
    kinds = ("table_metric", "table_row")
    if not any((h.get("meta") or {}).get("structured_kind") in kinds for h in hits):
        return hits
    blocks = defaultdict(set)
    pages = defaultdict(list)
    for hit in hits[:160]:
        meta = hit.get("meta") or {}
        key = page_key(hit)
        if not key or meta.get("citation_plan_evidence_quote"):
            continue
        kind = meta.get("structured_kind")
        label = str(meta.get("table_number") or "")
        if kind == "table_row" and re.fullmatch(r"[1-9]\d{0,2}", label):
            blocks[key, label].add(str(meta.get("table_block_id") or ""))
        elif not kind and "|" in (text := str(hit.get("text") or "")):
            pages[key].append(text)

    sources = {}
    for (key, label), ids in blocks.items():
        if len(ids) == 1 and "" not in ids:
            sources[key, label] = {
                row: text for text in pages[key] for row in table_rows(text, label)
            }
    result = []
    for rank, hit in enumerate(hits):
        meta = hit.get("meta") or {}
        if meta.get("structured_kind") not in kinds:
            result.append(hit)
            continue
        if rank >= 160 or meta.get("structured_kind") != "table_row" or meta.get("citation_plan_evidence_quote"):
            continue
        page = sources.get((page_key(hit), str(meta.get("table_number") or "")), {})
        matches = [row for row in page if row.matches(meta)]
        if len(matches) == 1:
            row = matches[0]
            result.append({**hit, "text": page[row], "meta": {
                **meta, "citation_plan_evidence_quote": row.row, "local_table_row": True,
            }})
    return result


def bind_table_passages(query: str, hits: list[dict], *, comparison_context: bool = True) -> list[dict]:
    """Use only the current scoped BM25 pool. Synthetic search strings are never quoted here."""
    label = table_request(query)
    if not label:
        return _implicit_rows(hits) if implicit_table_query(query) else hits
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

    if not joint_table_request(prompt):
        return _metric_rows(prompt, blocks, structured, ordinary, passages if comparison_context else {})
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
        if len(leaders) > 2 or (not best[0] and len(candidates) > 1):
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
    label = table_request(query)
    if not label or len(selected) < 2:
        return selected
    bound = [(i, h) for i, h in enumerate(hits, 1) if (h.get("meta") or {}).get("local_table_row")
             or (h.get("meta") or {}).get("local_table_prose") == label
             or (h.get("meta") or {}).get("local_table_caption") == label]
    if not bound:
        return selected
    visible = {i for i, _ in bound}
    return [*bound, *(item for item in selected if item[0] not in visible)][:len(selected)]
