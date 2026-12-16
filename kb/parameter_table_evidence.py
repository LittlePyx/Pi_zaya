"""Ground a single parameter lookup in a literal, same-page two-column table."""
from __future__ import annotations

import re

from kb.evidence_tables import (
    TableRow, _ROMAN, _labels, page_key, roman_table_labels, table_rows,
)
from kb.table_index import _split_markdown_row

_REQUEST = re.compile(r"\b(?:what|value|estimate|median|report(?:ed)?)\b|多少|数值|估计值|中位数", re.I)
_OTHER = re.compile(r"\b(?:and|or|both|compare\w*|vs|versus|not|why|explain\w*|caption|prose)\b"
                    r"|比较|对照|和|分别|不是|为何|解释|正文|表注|、", re.I)
_FILLER = re.compile(r"\b(?:in|the|what|is|are|reported|value|for|of|from|according|to|given|"
                     r"median|estimate|does|report|please|show|me)\b|[中的是为在给出报告请问]|数值|多少|估计值|中位数", re.I)
_SUBSCRIPT = re.compile(r"\s*\$\{\}_\{([a-zA-Z0-9⊙]{1,12})\}\$")
_VALUE = re.compile(r"\$[−+-]?\d+(?:\.\d+)?\^\{\+\d+(?:\.\d+)?\}_\{[−-]\d+(?:\.\d+)?\}\$"
                    r"(?: [a-zA-ZµμΩ]{1,7}(?:\s*\$\{\}_\{⊙\}\$)?)?|\d+(?:\.\d+)?%")


def _request(query: str) -> tuple[str, str]:
    question = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0].strip()
    if (not question or len(question) > 480 or not _ROMAN.search(question) or len(re.findall("[?？]", question)) > 1
            or not _REQUEST.search(question) or _OTHER.search(question) or _labels(question)):
        return "", ""
    labels = roman_table_labels(question)
    if len(labels) != 1 or len(_ROMAN.findall(question)) != 1:
        return "", ""
    return next(iter(labels)), _ROMAN.sub(" ", question)


def _stub(meta: dict, label: str) -> bool:
    headers = meta.get("table_headers")
    caption = meta.get("table_caption")
    return (meta.get("structured_kind") == "table_row" and meta.get("table_number") == 0
            and isinstance(headers, list) and len(headers) == 2 and bool(headers[0]) and headers[1] == ""
            and type(meta.get("table_row_index")) is int and meta["table_row_index"] > 0
            and isinstance(caption, str) and roman_table_labels(caption) == {label}
            and isinstance(meta.get("table_row_label"), str) and 1 < len(meta["table_row_label"]) <= 160)


def _field(prompt: str, meta: dict) -> bool:
    name = _SUBSCRIPT.sub(r"\1", meta["table_row_label"])
    if "$" in name or "|" in name:
        return False
    variants = [name]
    # Parenthetical notation may qualify a full multiword name. Never
    # strip a condition from a single variable or from the user's query.
    prefix, mark, _ = name.partition(" (")
    if mark and re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+)+", prefix):
        variants.append(prefix)
    if re.match(r"^log\d+ \w+ \w+", name):
        variants.append(re.sub(r"^log\d+ ", "log ", name))
    for variant in variants:
        pattern = r"(?<![\w.+−-])" + re.escape(variant) + r"(?![\w-])"
        flags = re.ASCII if any(c in variant for c in "(<>⊙") else re.ASCII | re.I
        rest, n = re.subn(pattern, " ", prompt, flags=flags)
        if n != 1:
            continue
        rest = _FILLER.sub(" ", rest).strip(" ,，.。?？:：\t\n")
        # An optional source identifier must be in the adjacent caption.
        if not rest or (re.fullmatch(r"[A-Za-z][\w-]{2,39}", rest, re.ASCII)
                        and any(c.isdigit() for c in rest) and re.search(r"(?<!\w)" + re.escape(rest) + r"(?!\w)", meta["table_caption"])):
            return True
    return False


def requested_parameter(query: str, meta: dict) -> str:
    label, prompt = _request(query)
    return label if label and _stub(meta, label) and _field(prompt, meta) else ""


def _source_row(text: str, label: str, meta: dict) -> TableRow | None:
    if not text or re.search(r"(?m)^\s*(?:~~~|\x60{3})", text):
        return None
    rows = table_rows(text, label)
    if len(rows) < 4 or any(r.note for r in rows):
        return None
    names = [_split_markdown_row(r.row)[0] for r in rows]
    if len(set(names)) != len(rows):
        return None
    match = next((r for r in rows if r.matches(meta)), None)
    if match and _VALUE.fullmatch(_split_markdown_row(match.row)[1]):
        return match
    return None


def verified_parameter_row(hit: dict, quote: str) -> TableRow | None:
    m = hit.get("meta") or {}
    label = m.get("local_parameter_row")
    if (not isinstance(label, str) or not label or not _stub(m, label) or not page_key(hit)
            or m.get("local_table_row") is not True
            or m.get("local_table_header") or not quote or quote != m.get("citation_plan_evidence_quote")):
        return None
    row = _source_row(str(hit.get("text") or ""), label, m)
    return row if row and quote == row.row else None


def bind_parameter_row(query: str, hits: list[dict], chunks: list[dict]) -> list[dict] | None:
    """The index can veto ambiguity or prove the row, never supply a new candidate."""
    label, prompt = _request(query)
    if not label:
        return None

    def named(hit: dict) -> bool:
        m = hit.get("meta") or {}
        return _stub(m, label) and _field(prompt, m) and bool(page_key(hit))

    found = [h for h in hits[:160] if named(h)]
    if not found:
        return None
    if len(found) != 1:
        return []
    selected = found[0]
    m = selected["meta"]
    key = page_key(selected)
    indexed = [h for h in chunks if named(h)]
    if (len(indexed) != 1 or page_key(indexed[0]) != key or m.get("citation_plan_evidence_quote")
            or indexed[0]["meta"].get("table_block_id") != m.get("table_block_id")
            or indexed[0]["meta"].get("citation_plan_evidence_quote")
            or indexed[0].get("text") != selected.get("text")):
        return []
    candidates = []
    for chunk in chunks:
        info = chunk.get("meta") or {}
        if (info.get("structured_kind") or info.get("page_start") != m["page_start"]
                or page_key(chunk) != key or info.get("citation_plan_evidence_quote")):
            continue
        text = str(chunk.get("text") or "")
        row = _source_row(text, label, m)
        if (row and row.matches(indexed[0]["meta"])
                and str(selected.get("text") or "").endswith("= " + _split_markdown_row(row.row)[1])):
            candidates.append({**selected, "text": text, "meta": {
                **m, "local_parameter_row": label, "local_table_row": True, "citation_plan_evidence_quote": row.row,
            }})
    return candidates if len(candidates) == 1 else []
