"""Conservative source checks for joint table and prose lookups in a local answer."""
from __future__ import annotations

import re
from dataclasses import dataclass

from kb.evidence_questions import question_parts
from kb.excerpt_boundaries import MAX_PREVIEW, SENTENCE_SPLIT, single_page
from kb.retrieval_source_scope import source_path_key
from kb.source_filters import is_temporary_source_path
from kb.table_index import _is_separator_row, _split_markdown_row

_TABLE = re.compile(r"(?<![A-Za-z])(?:table|tab\.?)\s*(S?\d{1,3})(?![A-Za-z0-9]|\.\d)"
                    r"|表\s*(S?\d{1,3})(?![A-Za-z0-9]|\.\d)", re.I)
_ROMAN = re.compile(r"(?:(?i:\b(?:table|tab\.?))\s+|表\s*)([IVX]{1,7})(?![A-Za-z0-9])")
_CAPTION_LABEL = r"(?:table|tab\.?|表)\s*(?:S?\d{1,3}|(?-i:[IVX]{1,7}))\s*[.:：。–—-]"
_CAPTION = re.compile(r"^\s*(?:\*{1,2})?" + _CAPTION_LABEL, re.I)
_EMPHASIZED_LABEL = re.compile(r"^(\*{1,2})(" + _CAPTION_LABEL + r")\1(?=\s|$)", re.I)
_JOINT = re.compile(r"正文|文中|表注|原文|说明|解释|解读|核对|对照|讨论|"
                    r"\b(?:text|prose|explain\w*|explanation\w*|discuss\w*|caption|footnotes?|notes?|interpret\w*)\b", re.I)
_NOTE = re.compile(r"^(?:\*{0,2})(?:notes?\b|footnote\b|表注|注)[\s.:：]|^[†‡*]\s+", re.I)
_COLLAPSED = re.compile(r"\d(?:[.%])?\s+[-+−]?\d")
_NUMBER = re.compile(r"(?<![A-Za-z])[-+−]?\d+(?:[.,]\d+)*%?")


def _labels(text: str) -> set[str]:
    return {(m[1] or m[2]).upper() for m in _TABLE.finditer(text)}


def roman_table_labels(text: str) -> set[str]:
    return {token for token in _ROMAN.findall(text) if re.fullmatch(r"X{0,3}(?:IX|IV|V?I{0,3})", token)}


def joint_table_request(query: str) -> str:
    prompt = re.split(r"(?im)^QUERY SCOPE:", query[:1600], maxsplit=1)[0]
    labels = _labels(prompt)
    return next(iter(labels)) if len(labels) == 1 and _JOINT.search(prompt) else ""


def table_request(query: str) -> str:
    """One named table, requested jointly with prose or in independent parts."""
    prompt = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0]
    if len(prompt) > 1600:
        return ""
    labels = _labels(prompt)
    return next(iter(labels)) if len(labels) == 1 and (_JOINT.search(prompt) or question_parts(prompt)) else ""


def implicit_table_query(query: str) -> bool:
    """Only multi-part questions that do not ask for a specific numbered table."""
    prompt = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0]
    return len(prompt) <= 1600 and not _labels(prompt) and bool(question_parts(prompt))


def page_key(hit: dict) -> tuple[str, str] | None:
    meta = hit.get("meta") or {}
    source = source_path_key(meta.get("source_path"))
    if (not source or is_temporary_source_path(source) or meta.get("evidence_ready") is False
            or not single_page(meta)):
        return None
    return source, str(meta["page_start"])


@dataclass(frozen=True)
class TableRow:
    label: str
    caption: str
    header: str
    row: str
    index: int
    note: str

    def caption_literal(self, text: str) -> str:
        matches = [line for line in text.splitlines() if 0 < len(line) <= MAX_PREVIEW
                   and _EMPHASIZED_LABEL.sub(r"\2", line) == self.caption]
        return matches[0] if len(matches) == 1 else ""

    def literal(self, text: str, *, include_header: bool) -> str:
        """Only the first row can be quoted contiguously with the original header."""
        if not include_header:
            return self.row
        if self.index != 1:
            return ""
        lines = text.splitlines(keepends=True)
        for i, line in enumerate(lines[:-2]):
            if (line.strip() == self.header and lines[i + 2].strip() == self.row
                    and _is_separator_row(_split_markdown_row(lines[i + 1].strip()))):
                literal = "".join(lines[i:i + 3]).strip()
                if len(literal) <= MAX_PREVIEW:
                    return literal
        return ""

    def display(self) -> dict:
        headers = _split_markdown_row(self.header)
        values = _split_markdown_row(self.row)
        return {
            "caption": self.caption, "headers": headers, "values": values, "note": self.note,
            "check_columns": (len(set(headers)) < len(headers) or not all(headers)
                              or any(_COLLAPSED.search(v) for v in values[1:])),
        }

    def matches(self, meta: dict) -> bool:
        values = _split_markdown_row(self.row)
        # A structured row can have several subject fields. Never fill in a
        # missing cell from another row, or infer order from metric summaries.
        label = str(meta.get("table_row_label") or "")
        # In a two-cell row the first cell cannot be two subject fields.
        # A spaced slash can be a literal ratio in the parameter name.
        names = [label] if len(values) == 2 else label.split(" / ")
        number = "0" if self.label in roman_table_labels(self.caption) else self.label.lstrip("S")
        return (
            meta.get("structured_kind") == "table_row" and bool(meta.get("table_block_id"))
            and str(meta.get("table_number")) == number
            and meta.get("table_row_index") == self.index and meta.get("table_caption") == self.caption
            and meta.get("table_headers") == _split_markdown_row(self.header)
            and all(names) and len(names) < len(values) and names == values[:len(names)]
        )


def table_rows(text: str, label: str) -> list[TableRow]:
    """Require an adjacent numbered caption and a rectangular, literal Markdown block."""
    if not label or "|" not in text or len(text) > 32_000:
        return []
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    found = []
    for i, header in enumerate(lines[:-2]):
        if not header.startswith("|") or not header.endswith("|"):
            continue
        count = len(_split_markdown_row(header))
        if not 2 <= count <= 32 or len(header) > 640:
            continue
        divider = _split_markdown_row(lines[i + 1])
        if len(divider) != count or not _is_separator_row(divider):
            continue
        end = i + 2
        while end < len(lines) and lines[end].startswith("|") and lines[end].endswith("|"):
            end += 1
        captions = [j for j in (i - 1, end) if 0 <= j < len(lines) and _CAPTION.match(lines[j])]
        if len(captions) != 1:
            continue
        raw_caption = lines[captions[0]]
        if (_labels(raw_caption) | roman_table_labels(raw_caption)) != {label}:
            continue
        # The converter emphasizes the label, while source blocks store it
        # as plain text. Leave the rest of the caption and every cell intact.
        caption = _EMPHASIZED_LABEL.sub(r"\2", raw_caption)
        rows = lines[i + 2:end]
        if found or len(caption) > 420 or not rows or any(
            len(_split_markdown_row(r)) != count or re.search(r"<br\b|<!--|<table\b", r, re.I) for r in rows
        ):
            return []
        after = end + int(captions[0] == end)
        note = lines[after] if after < len(lines) and _NOTE.match(lines[after]) else ""
        if len(note) > 420 or _labels(note) - {label}:
            note = ""
        found = [TableRow(label, caption, header, row, n, note) for n, row in enumerate(rows, 1)
                 if len(row) <= MAX_PREVIEW and _NUMBER.search(row) and "](" not in row]
    return found


def verified_table_row(hit: dict, quote: str) -> TableRow | None:
    meta = hit.get("meta") or {}
    if meta.get("local_table_row") is not True or not page_key(hit):
        return None
    if meta.get("local_grouped_row"):
        from kb.grouped_table_evidence import verified_grouped_row

        return verified_grouped_row(hit, quote)
    if meta.get("local_parameter_row"):
        from kb.parameter_table_evidence import verified_parameter_row

        return verified_parameter_row(hit, quote)
    labels = _labels(str(meta.get("table_caption") or ""))
    if len(labels) != 1:
        return None
    text = str(hit.get("text") or "")
    rows = table_rows(text, next(iter(labels)))
    header = meta.get("local_table_header") is True
    return next((row for row in rows if quote and row.matches(meta)
                 and row.literal(text, include_header=header) == quote), None)


def prose_mentions(text: str, label: str) -> list[str]:
    """A caption, note, or reference to several tables is not a standalone explanation."""
    return [
        s for line in text[:32_000].splitlines()
        if not line.lstrip().startswith(("|", "#", "<", "![")) and not _CAPTION.match(line) and not _NOTE.match(line)
        for token in SENTENCE_SPLIT.split(line)
        if 16 <= len(s := token.strip()) <= MAX_PREVIEW and _labels(s) == {label} and "|" not in s
        and not re.search(r"(?:tables?|表)\s*S?\d+\s*(?:[-–—,，、]|and\b|和|与)\s*S?\d+", s, re.I)
    ]


def link_table_questions(review: list[dict], tables: list[dict]) -> None:
    """Supply navigation for an elliptical 'what does the text say?' without inferring support."""
    anchors = {t["anchor"] for t in tables}
    prose = list(dict.fromkeys(t["prose_anchor"] for t in tables if t["prose_anchor"]))
    for item in review:
        if anchors.intersection(item["anchors"]) and _labels(item["question"]):
            item.update(status="partial", reason="table", anchors=[a for a in item["anchors"] if a in anchors])
        elif (prose and item["status"] == "missing" and re.fullmatch(
            r"(?:what (?:does|did) the (?:text|prose|discussion) (?:say|report|explain)(?: about (?:it|this))?"
            r"|(?:正文|文中)(?:如何|怎么)(?:解释|说明|描述)(?:这一结果|这个结果|该结果)?)", item["question"], re.I,
        )):
            item.update(status="partial", reason="prose", anchors=prose[:2])
