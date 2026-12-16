"""Resolve a user-specified work without treating a mention or quotation as a filter."""
from __future__ import annotations

import re
import unicodedata
from pathlib import PurePosixPath

TITLE_FIELDS = ("title", "paper_title", "doc_title", "source_title")
_PREFIX = re.compile(
    r"^\s*(?:(?:in|from|according to)\s+(?:(?:the|this)\s+)?(?:(?:paper|study|article|report|book)\s+)?"
    r"|(?:请)?(?:在|根据|依据|关于|从)?(?:论文|文章|报告|研究)?\s*(?=[《“]))"
    # A title may quote a term. Only allow a balanced inner pair.
    r'(?:“([^”\r\n]{3,500})”|《([^》\r\n]{3,500})》|"([^"\r\n]{0,500}(?:"[^"\r\n]{1,500}"[^"\r\n]{0,500})?)")'
    r"\s*(?:(?:一文)?(?:中|里)(?:所述)?\s*[,，:：]?\s*|[,，:：—]\s*)", re.I,
)
_OTHER_WORK = re.compile(
    r'["“《]|\b(?:versus|vs\.?|other (?:works?|articles?|papers?|studies|sources)|another (?:paper|study|article)|'
    r'compare(?:d)? (?:the )?(?:two |both )?(?:works|papers|studies|articles)|'
    r'compare (?:it|this (?:paper|study)) (?:with|to))\b|另一篇|其他(?:论文|文献)|两篇|跨文献', re.I,
)


def _key(value: str) -> str:
    name = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    if len(name) > 500 or sum(c.isalnum() for c in name) < 6:
        return ""
    return name


def split_title(question: str) -> tuple[str, str] | None:
    if len(question) > 1600 or not (match := _PREFIX.match(question)):
        return None
    title = _key(next((v for v in match.groups() if v), ""))
    rest = question[match.end():].strip()
    if title and rest and not _OTHER_WORK.search(rest):
        return title, rest
    return None


def paper_titles(rows: list[dict], sources: dict[str, tuple[int, ...]]) -> dict[str, str]:
    """An exact metadata title or opening heading must resolve to only one active source."""
    titles: dict[str, str] = {}
    for source, indices in sources.items():
        first = rows[indices[0]]
        meta = first["meta"]
        names = [PurePosixPath(source).stem]
        if not meta.get("structured_kind"):
            names.extend(str(meta.get(k) or "") for k in TITLE_FIELDS)
            if str(meta.get("page_start") or "1") == "1":
                headline = re.match(r"^\s*#[ \t]+([^\r\n]{3,500})(?:\r?\n|$)", str(first.get("text") or "")[:1000])
                if headline:
                    names.append(headline[1])
        for name in names:
            if key := _key(name):
                if titles.setdefault(key, source) != source:
                    titles[key] = ""
    return titles
