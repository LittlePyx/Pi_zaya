"""Bind a named grouped-table result to a literal row in the same indexed page."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import re

from kb.evidence_tables import TableRow, _TABLE, _labels, page_key, table_request, table_rows
from kb.table_index import _is_separator_row, _split_markdown_row

_PAGE = re.compile(r"(?im)^[^\S\n]*<!--[ \t]*kb_page[ \t]*:[ \t]*(\d{1,7})[ \t]*-->[^\S\n]*$")
_COMPARE = re.compile(r"\b(?:compar\w*|versus|vs|both|respectively)\b|比较|分别|对比|两者", re.I)
_CODE = re.compile(r"(?<!\w)(?:[a-z][a-z_-]*\d|\d+[a-z])[\w.-]*", re.I | re.ASCII)
_DURATION = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s*(?:hours?|days?|小时|天)(?![a-z])", re.I | re.ASCII)


def _parents(headers: list[str]) -> tuple[str, ...]:
    """A repeated list of metrics under at least two distinct conditions."""
    if not isinstance(headers, list) or not 5 <= len(headers) <= 32 or not all(
        isinstance(h, str) and 0 < len(h) <= 160 for h in headers
    ):
        return ()
    groups: dict[str, list[str]] = {}
    for header in headers[1:]:
        if header.count(" / ") != 1:
            return ()
        parent, metric = header.split(" / ")
        if not parent or not metric or len(parent) > 80:
            return ()
        if parent in groups and parent != next(reversed(groups)):
            return ()
        groups.setdefault(parent, []).append(metric)
    first = next(iter(groups.values()))
    if (len(groups) < 2 or len(first) < 2 or len(set(first)) != len(first)
            or any(metrics != first for metrics in groups.values())):
        return ()
    return tuple(groups)


def _digest(meta: dict, row: TableRow, text: str) -> str:
    # The path can change after a library move. The printed page, block,
    # heading, row, ordinal and the entire supporting chunk must still agree.
    fields = [meta["page_start"], meta["table_block_id"], row.label, row.caption,
              row.header, row.row, row.index, row.note, text]
    return sha256(json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _grid_rows(text: str):
    """Yield only lines under a literal header and a matching separator."""
    if not text or len(text) > 32_000 or "|" not in text:
        return
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    for i, head in enumerate(lines[:-2]):
        if not head.startswith("|") or not head.endswith("|"):
            continue
        rule = lines[i + 1]
        if not (rule.startswith("|") and rule.endswith("|") and "-" in rule):
            continue
        divider = _split_markdown_row(rule)
        if len(divider) != len(_split_markdown_row(head)) or not _is_separator_row(divider):
            continue
        for line in lines[i + 2:]:
            if (not line.startswith("|") or not line.endswith("|")
                    or len(_split_markdown_row(line)) != len(divider)):
                break
            yield head, line


def stamp_grouped_rows(markdown: str, rows: list[dict], chunks: list[dict]) -> None:
    """Check the caption before splitting and the repeated header after splitting."""
    by_page = defaultdict(list)
    for hit in rows:
        meta = hit["meta"]
        if (meta.get("structured_kind") == "table_row" and meta.get("table_number")
                and meta.get("page_start") == meta.get("page_end") and _parents(meta.get("table_headers"))):
            by_page[meta.get("page_start")].append(meta)
    if not by_page:
        return
    markers = list(_PAGE.finditer(markdown))
    numbers = [int(m[1]) for m in markers]
    if numbers != sorted(set(numbers)) or 0 in numbers:
        return
    texts = defaultdict(list)
    for chunk in chunks:
        m = chunk["meta"]
        if m.get("page_start") in by_page and m["page_start"] == m.get("page_end"):
            for key in _grid_rows(chunk["text"]):
                texts[m["page_start"], key].append(chunk["text"])
    for i, page in enumerate(numbers):
        if page not in by_page:
            continue
        end = markers[i + 1].start() if i + 1 < len(markers) else len(markdown)
        body = markdown[markers[i].end():end]
        if re.search(r"(?m)^\s*(?:~~~|```)", body):
            continue
        by_label = {}
        for meta in by_page[page]:
            label = str(meta["table_number"])
            if label not in by_label:
                by_label[label] = {r.index: r for r in table_rows(body, label)}
            row = by_label[label].get(meta["table_row_index"])
            if (row and not row.note and row.matches(meta) and not row.display()["check_columns"]
                    and all(_split_markdown_row(row.row)) and not re.search(r"[\r\n|]", meta["table_row_label"])):
                matches = texts[page, (row.header, row.row)]
                if len(matches) == 1:
                    meta["table_group_digest"] = _digest(meta, row, matches[0])


def _literal_row(text: str, meta: dict) -> TableRow | None:
    digest = meta.get("table_group_digest")
    index = meta.get("table_row_index")
    label = str(meta.get("table_number") or "")
    caption = meta.get("table_caption")
    if (not digest or type(index) is not int or index < 1 or not _parents(meta.get("table_headers"))
            or not isinstance(caption, str) or _labels(caption) != {label}
            or not isinstance(meta.get("table_block_id"), str) or type(meta.get("page_start")) is not int):
        return None
    for head, line in _grid_rows(text):
        row = TableRow(label, caption, head, line, index, "")
        if row.matches(meta) and _digest(meta, row, text) == digest:
            return row
    return None


def verified_grouped_row(hit: dict, quote: str) -> TableRow | None:
    meta = hit.get("meta") or {}
    if (not quote or not page_key(hit) or meta.get("local_table_row") is not True
            or meta.get("local_grouped_row") is not True or meta.get("local_table_header")
            or meta.get("citation_plan_evidence_quote") != quote):
        return None
    row = _literal_row(str(hit.get("text") or ""), meta)
    return row if row and row.row == quote else None


def _named(text: str, name: str) -> bool:
    return bool(re.search(r"(?<![\w.+−-])" + re.escape(name) + r"(?![\w-]|\.\d)", text, re.I | re.ASCII))


def _prompt(query: str) -> str:
    return re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0].strip()


def grouped_request(query: str) -> str:
    prompt = _prompt(query)
    if len(prompt) > 1600:
        return ""
    labels = _labels(prompt)
    if len(labels) != 1 or len(re.findall(r"[?？]", prompt)) > 1 or _COMPARE.search(prompt):
        return ""
    # A comma after a table locator does not start a second question.
    single = re.sub(r"((?:table|tab\.?|表)\s*S?\d{1,3}\s*中?)\s*[,，]", r"\1 ", prompt, flags=re.I)
    if table_request(single):
        return ""
    return next(iter(labels))


def _mentions_group(prompt: str, group: str) -> bool:
    if _named(prompt, group):
        return True
    time = re.fullmatch(r"(\d+) (hours?|days?)", group, re.I)
    if not time:
        return False
    unit = "小时" if time[2].lower().startswith("hour") else "天"
    return _named(prompt, time[1] + unit) or _named(prompt, time[1] + " " + unit)


def _named_row(prompt: str, meta: dict) -> bool:
    name = meta.get("table_row_label")
    return isinstance(name, str) and 2 <= len(name) <= 80 and not name.isdecimal() and _named(prompt, name)


def requested_group(query: str, meta: dict) -> str:
    """Return only the original parent label of the unique requested column group."""
    prompt = _prompt(query)
    if (grouped_request(prompt) != str(meta.get("table_number")) or not _named_row(prompt, meta)
            or len(_DURATION.findall(prompt)) > 1):
        return ""
    groups = [p for p in _parents(meta.get("table_headers")) if _mentions_group(prompt, p)]
    return groups[0] if len(groups) == 1 else ""


def bind_grouped_row(query: str, hits: list[dict], chunks: list[dict]) -> list[dict] | None:
    """Check one named grouped row in the current BM25 window.

    None leaves other requests unchanged. An empty result withholds an
    unverified row. The scoped index is used for uniqueness and provenance
    only, never to add a candidate to the retrieved window.
    """
    label = grouped_request(query)
    if not label:
        return None
    prompt = _prompt(query)

    def named(hit: dict) -> bool:
        m = hit.get("meta") or {}
        return (m.get("structured_kind") == "table_row" and str(m.get("table_number")) == label
                and _named_row(prompt, m) and bool(page_key(hit)))

    window = hits[:160]
    matches = [h for h in window if named(h) and _parents(h["meta"].get("table_headers"))]
    if not matches:
        # A code-like row name plus a printed condition is a specific lookup.
        # In particular, withhold nearby rows when the requested code is absent.
        if _CODE.search(_TABLE.sub(" ", _DURATION.sub(" ", prompt))):
            for hit in window:
                m = hit.get("meta") or {}
                if str(m.get("table_number")) == label and any(
                    _mentions_group(prompt, p) for p in _parents(m.get("table_headers"))
                ):
                    return []
        return None
    if len(matches) != 1:
        return []
    target = matches[0]
    meta = target["meta"]
    group = requested_group(prompt, meta)
    if not group or not meta.get("table_group_digest") or meta.get("citation_plan_evidence_quote"):
        return []
    key = page_key(target)
    same = [h for h in chunks if named(h)]
    if (len(same) != 1 or page_key(same[0]) != key
            or same[0]["meta"].get("table_group_digest") != meta["table_group_digest"]):
        return []
    for raw in chunks:
        m = raw.get("meta") or {}
        if (m.get("structured_kind") or m.get("page_start") != meta["page_start"]
                or page_key(raw) != key or m.get("citation_plan_evidence_quote")):
            continue
        text = str(raw.get("text") or "")
        if row := _literal_row(text, meta):
            return [{**target, "text": text, "meta": {
                **meta, "local_table_row": True, "local_grouped_row": True,
                "local_grouped_column": group, "citation_plan_evidence_quote": row.row,
            }}]
    return []
