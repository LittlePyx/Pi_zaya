"""Source coordinates and conservative elision for local multi-sentence excerpts."""
from __future__ import annotations

import re

MAX_PREVIEW = 340
MAX_PAIRED_PREVIEW = 480
MAX_BINDING = 900
ELLIPSIS = " […] "
# Include punctuation in the source interval. A reference like Fig. 2 does
# not end the sentence.
SENTENCE_SPLIT = re.compile(
    r"(?<!\bref\.)(?<!\brefs\.)(?<!\bFig\.)(?<!\bFigs\.)(?<!\bEq\.)(?<!\bEqs\.)(?<!\bTab\.)(?<!\bSec\.)"
    r"(?<!\bet al\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\bcf\.)(?<!\bNo\.)"
    r"(?<=[.!?])\s+|(?<=[。！？])\s*|\n\s*\n", re.I,
)
BLOCK_BOUNDARY = re.compile(r"<!--\s*kb_page|(?m:^[ \t]*(?:#{1,6} |!\[|\||~~~|[$][$]|\x60{3}|<table\b))", re.I)
_FORMAL_NAMES = {"命题": "proposition", "引理": "lemma", "定理": "theorem", "推论": "corollary", "定义": "definition"}
_NUMBERED = re.compile(
    r"(?<![A-Za-z])(" + "|".join([*_FORMAL_NAMES, *_FORMAL_NAMES.values()])
    + r")\s*(\d{1,3}(?:\.\d{1,3}){0,2})(?![\dA-Za-z]|\.\d)", re.I,
)
_QUALIFIER = re.compile(
    r"\b(?:however|but|although|despite|whereas|instead|except|unless|contrary|incorrect|"
    r"errat\w+|correction|if|only|without|not|never|no|fail\w*|yet|limited|invalid\w*|cannot)\b"
    r"|n['’]t\b|但|然而|更正|除非|仅|不|未|无|否|限制|条件|相反|错误|如果|尽管", re.I,
)


def single_page(meta: dict) -> bool:
    start = str(meta.get("page_start") or "")
    return start.isdecimal() and bool(start.strip("0")) and start == str(meta.get("page_end"))


def _label(match: re.Match) -> str:
    return _FORMAL_NAMES.get(match[1], match[1].lower()) + " " + match[2]


def numbered_labels(query: str) -> list[str]:
    """Use only explicit mathematical statement numbers before a scope suffix."""
    prompt = re.split(r"(?im)^QUERY SCOPE:", query[:1600], maxsplit=1)[0]
    return list(dict.fromkeys(map(_label, _NUMBERED.finditer(prompt))))[:4]


def statement_start(text: str, labels: list[str]) -> int | None:
    """A sentence or heading boundary distinguishes a statement from 'see Theorem 1'."""
    for match in _NUMBERED.finditer(text, 0, 32_000):
        if _label(match) not in labels:
            continue
        left = text[max(0, match.start() - 60):match.start()]
        if re.search(r"(?:^|\n|[。.!?:：])\s*(?:#{1,6}\s*)?(?:\*{1,2})?$", left):
            return match.start()
    return None


def statement_window(text: str, labels: list[str], meta: dict) -> dict | None:
    """Keep an explicit statement label with the actual assumption or assertion."""
    if not single_page(meta) or (start := statement_start(text, labels)) is None:
        return None
    passage = text[start:start + MAX_PREVIEW + 1]
    ends = [m.start() for m in SENTENCE_SPLIT.finditer(passage)]
    if start + len(passage) == len(text) and len(passage) <= MAX_PREVIEW:
        ends.append(len(passage))
    if not ends:
        return None
    end = ends[0]
    if len(ends) > 1 and end <= 110:
        end = ends[1]
    raw = passage[:end].strip()
    if len(raw) < 24 or BLOCK_BOUNDARY.search(raw):
        return None
    return {"local_evidence_excerpt": raw, "local_excerpt_joined": end != ends[0], "local_phrase_match": True}


def safe_gap(text: str) -> bool:
    return not (_QUALIFIER.search(text) or BLOCK_BOUNDARY.search(text))


def displayed_excerpt(raw: str, meta: dict) -> str:
    """Replay two or three whole sentences. Never remove part of a sentence."""
    if (not meta.get("local_excerpt_joined") or meta.get("citation_plan_evidence_quote")
            or not single_page(meta) or not 0 < len(raw) <= MAX_BINDING
            or raw != meta.get("local_evidence_excerpt") or BLOCK_BOUNDARY.search(raw)):
        return ""
    gaps = meta.get("local_excerpt_gaps", [])
    if not isinstance(gaps, list) or len(gaps) > 2:
        return ""
    offsets = [(m.start(), m.end()) for m in SENTENCE_SPLIT.finditer(raw)]
    start = 0
    parts = []
    for gap in gaps:
        if not isinstance(gap, list) or len(gap) != 2 or not all(type(n) is int for n in gap):
            return ""
        a, b = gap
        if not (start < a < b < len(raw)) or not raw[a:b].strip() or not safe_gap(raw[a:b]):
            return ""
        if not any(i == a for i, _ in offsets) or not any(j == b for _, j in offsets):
            return ""
        parts.append(raw[start:a])
        start = b
    visible = ELLIPSIS.join([*parts, raw[start:]])
    if len(visible) > MAX_PAIRED_PREVIEW:
        return ""
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(visible.replace(ELLIPSIS, " ")) if s.strip()]
    if len(visible) > MAX_PREVIEW:
        # Only two complete numerical statements may share the extra space.
        if len(sentences) != 2 or any(len(s) > MAX_PREVIEW or not re.search(r"\d", s) for s in sentences):
            return ""
    return visible if 2 <= len(sentences) <= 3 else ""
