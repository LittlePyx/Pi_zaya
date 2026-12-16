"""Source coordinates and conservative elision for local multi-sentence excerpts."""
from __future__ import annotations

import re

from kb.excerpt_stages import MAX_STAGE_PREVIEW, stage_series
from kb.retrieval_source_scope import source_path_key

MAX_PREVIEW = 340
MAX_PAIRED_PREVIEW = 480
MAX_BINDING = 900
ELLIPSIS = " […] "
EXPLICIT_IDENTIFIER = re.compile(r"(?<![A-Za-z0-9])[A-Z]{1,8}[-‐]?\d{2,10}[A-Za-z]?(?![A-Za-z0-9])")
# Include punctuation in the source interval. A reference like Fig. 2 does
# not end the sentence.
SENTENCE_SPLIT = re.compile(
    r"(?<=[.!?])(?<!\bref\.)(?<!\brefs\.)(?<!\bFig\.)(?<!\bFigs\.)(?<!\bEq\.)(?<!\bEqs\.)(?<!\bTab\.)(?<!\bSec\.)"
    r"(?<!\bet al\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\bcf\.)(?<!\bNo\.)"
    r"\s+|(?<=[。！？])\s*|\n\s*\n", re.I,
)
# A labeled caption may itself supply evidence, but never join prose above it.
# Some PDFs expose a displayed equation as one inline math line and a tag.
BLOCK_BOUNDARY = re.compile(
    r"<!--|!\[|(?m:^[ \t]*(?:#{1,6}[ \t]|arXiv:\d{4}\.\d{4,5}(?:v\d+)?\b|\||~~~|[$][$]|\x60{3}|<table\b"
    r"|\$[^$\r\n]{2,1200}\$[ \t]*\r?\n[ \t]*\(\d{1,4}[a-z]?\)[ \t]*\r?$))"
    # Older converters turned linked panel prose ("Figure 7b shows ...")
    # into a bold label followed by the split panel letter.
    r"|\n[ \t]*\*\*(?:Table\s+S?\d{1,3}[a-z]?[.:]\*\*"
    r"|Figure\s+S?\d{1,3}[a-z]?[.:]\*\*(?![ \t]+[a-z] (?:show|depict|illustrate|compare|present|summarize)s?\b))",
    re.I,
)
_FORMAL_NAMES = {"命题": "proposition", "引理": "lemma", "定理": "theorem", "推论": "corollary", "定义": "definition"}
_NUMBERED = re.compile(
    "(" + "|".join(_FORMAL_NAMES) + r"|(?<![A-Za-z])(?:" + "|".join(_FORMAL_NAMES.values()) + ")"
    + r")\s*(\d{1,3}(?:\.\d{1,3}){0,2})(?![\dA-Za-z]|\.\d)", re.I,
)
_QUALIFIER = re.compile(
    r"\b(?:however|but|although|despite|whereas|instead|except|unless|contrary|incorrect|"
    r"errat\w+|correct(?:ed|ion|ions)|superseded|withdrawn|retracted|amended|revised|"
    r"if|only|without|not|never|no|fail\w*|yet|limited|invalid\w*|cannot)\b"
    r"|n['’]t\b|但|然而|更正|除非|仅|不|未|无|否|限制|条件|相反|错误|如果|尽管", re.I,
)
_SETTING_BREAK = re.compile(
    r"(?:^|[.!?。！？]\s*)\s*(?:[A-Z][\w-]+(?:\s+[A-Z][\w-]+){0,3}\s+(?:Data ?[Ss]et|[Ss]plit|[Cc]ohort)\d*|"
    r"(?:[Pp]re[- ]?[Tt]raining|[Ff]ine[- ]?[Tt]uning|Training|Testing|Validation|Inference)(?: [Ss]et)?"
    r"|[\w-]{1,20}(?:数据集|测试集|训练集|验证集)|预训练|微调|消融实验)\s*(?:[:：.。]|\n|$)"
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


def statement_sources(query: str, labels: list[str], hits: list[dict]) -> list[tuple[bool, list[str]]]:
    """Resolve an explicitly named paper before promoting a shared theorem number.

    Use metadata and the filename only. A directory name or a related-work
    mention inside the passage cannot establish the paper's identity.
    """
    prompt = re.split(r"(?im)^QUERY SCOPE:", query[:1600], maxsplit=1)[0]
    identifiers = {n.casefold() for n in re.findall(
        r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*[A-Z0-9][A-Za-z0-9]+(?![A-Za-z0-9])", prompt,
    )}
    names = identifiers.copy()
    named_labels: dict[str, set[str]] = {}
    for match in _NUMBERED.finditer(prompt):
        prefix = prompt[:match.start()].rstrip()
        before = re.search(r"(?<![A-Za-z0-9])([A-Z][A-Za-z0-9]{2,})(?:\s*(?:['’]s|的|中))?$", prefix)
        after = re.match(r"\s+(?:of|in|from)\s+([A-Z][A-Za-z0-9]{2,})\b", prompt[match.end():])
        for owner in (before, after):
            if owner:
                names.add(owner[1].casefold())
                named_labels.setdefault(_label(match), set()).add(owner[1].casefold())
    if not names:
        return [(True, labels)] * len(hits)
    owners: dict[str, set[str]] = {name: set() for name in names}
    sources = []
    for hit in hits:
        meta = hit.get("meta") or {}
        key = source_path_key(meta.get("source_path") or meta.get("source_name"))
        sources.append(key)
        if key:
            for field in (key, meta.get("title"), meta.get("source_name")):
                title = source_path_key(field).rsplit("/", 1)[-1]
                for name in owners.keys() & set(re.findall(r"[a-z0-9]+", title)):
                    owners[name].add(key)
    unique = {name: next(iter(paths)) for name, paths in owners.items() if len(paths) == 1}
    requested = set(unique.values())
    targets = {label: {unique[n] for n in tokens if n in unique}
               for label, tokens in named_labels.items() if tokens & identifiers or any(owners[n] for n in tokens)}
    if not requested:
        # A missing or ambiguous named source must not confer its label on
        # another paper. Ordinary unqualified requests still match by number.
        usable = [label for label in labels if label not in targets]
        return [(True, usable)] * len(hits)
    return [(key in requested, [label for label in labels if key in targets.get(label, requested)])
            for key in sources]


def statement_start(text: str, labels: list[str]) -> int | None:
    """A sentence or heading boundary distinguishes a statement from 'see Theorem 1'."""
    if not labels:
        return None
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


_POWER = r"(?:\$\^\{[+−-]?\d+\}\$|\^\{?[+−-]?\d+\}?|[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)"
_QUANTITY = re.compile(
    r"(?:[+−±-][ \t]{0,4})?(?:\d+(?:[.,]\d+)*|\.\d+)(?:[eE][+−-]?\d+)?"
    rf"[A-Za-zµμΩ%‰°]{{0,12}}{_POWER}?"
    rf"|[A-Za-zµμΩ]{{1,12}}{_POWER}"
)


def _whole_number_edge(text: str, edge: int) -> int:
    if 0 < edge < len(text):
        for token in _QUANTITY.finditer(text, max(0, edge - 96), edge + 96):
            if token.start() < edge < token.end():
                return token.start()
    return edge


def measurement_window(text: str, start: int, end: int, limit: int) -> tuple[int, int]:
    """Never start inside a signed measurement or end after only its mantissa."""
    start = _whole_number_edge(text, start)
    end = _whole_number_edge(text, min(end, start + limit))
    return start, max(start, end)


def clip_display(sentence: str, limit: int) -> str:
    """Clip a normalized preview without inventing a shorter number or unit."""
    end = _whole_number_edge(sentence, limit)
    out = sentence[:end]
    if len(sentence) > limit:
        # Rewind a split Latin word, formula or numeric token. CJK prose does
        # not require whitespace, so keep a boundary between Han characters.
        tail = re.search(r"[A-Za-z0-9.,+−^_$%{}⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺-]+$", out)
        if tail and re.match(r"[A-Za-z0-9+−^_$%{}⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺-]|[.,]\d", sentence[end:]):
            out = out[:tail.start()]
        if out.count("$") % 2:
            out = out.rsplit("$", 1)[0]
    return out.rstrip(" :;,.。；：")


def safe_gap(text: str) -> bool:
    return not (_QUALIFIER.search(text) or BLOCK_BOUNDARY.search(text) or _SETTING_BREAK.search(text))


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
    if len(visible) > MAX_STAGE_PREVIEW:
        return ""
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(visible.replace(ELLIPSIS, " ")) if s.strip()]
    if len(visible) > MAX_PREVIEW:
        # Adjacent sentences can include the intervening condition verbatim.
        # With elisions the larger allowance is only for two numerical statements.
        if any(len(s) > MAX_PREVIEW for s in sentences):
            return ""
        if len(visible) > MAX_PAIRED_PREVIEW and (
            gaps or re.search(r"\n\s*\n", raw) or not stage_series(sentences)
        ):
            return ""
        if gaps and (len(sentences) != 2 or any(not re.search(r"\d", s) for s in sentences)):
            return ""
    return visible if 2 <= len(sentences) <= 3 else ""
