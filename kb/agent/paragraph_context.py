"""Keep a proved sentence and the adjacent setup or qualification in one literal passage."""
from __future__ import annotations

import re

from kb.evidence_coverage import bibliography_fragment, bibliography_heading
from kb.evidence_method_balance import distinctive_terms
from kb.evidence_questions import _words
from kb.excerpt_boundaries import (
    BLOCK_BOUNDARY, MAX_PAIRED_PREVIEW, MAX_PREVIEW, SENTENCE_SPLIT, displayed_excerpt, numbered_labels, single_page,
)

from .excerpt_context import detached_cells, title_or_ticks

_STOP = re.compile(r"""[.?!。？！][”’"')）\]]*$""")
_REFERENCE = re.compile(
    r"^(?:it|its|they|these|this|that|those|their|such|here|however|therefore|thus|instead|"
    r"consequently|furthermore|specifically|moreover|in particular|in contrast|for (?:this|example)|"
    r"as a result|to this end|the (?:results?|former|latter|above|same))\b|"
    r"^(?:这|上述|该|其中|由此|因此|然而|相反|即使|但|例如|具体来说)", re.I,
)
_SEQUENCE = re.compile(
    r"^(?:the (?:first one|second one|other)|we (?:also|then|further|next)|"
    r"there (?:are|were) (?:a total of )?\d+|a full list of)\b|^(?:前者|后者|其余|我们还|随后)", re.I,
)
_SUPPORT = frozenset("data dataset sample observation participant training procedure experiment test".split())
_COLLECTION = frozenset("data dataset response sample observation record measurement".split())
_REFER = re.compile(r"\b(?:the|this|these|those|same) (?:data ?sets?|data|samples?|observations?|participants?|"
                    r"training|procedure|experiments?|tests?)\b", re.I)
_LIMIT = re.compile(
    r"\b(?:only (?:if|when|for|in)|unless|except|limited to|does not|do not|did not|"
    r"no (?:significant|evidence)|not applicable)\b|(?:仅适用|仅限|不适用|未发现|不显著)", re.I,
)
_FOLLOW_UP = re.compile(
    r"\b(?:also|further|additionally|similarly|therefore|likewise|in contrast|by contrast|whereas|however)\b"
    r"|(?:也表明|还显示|进一步|此外|因此|同样|然而|相反)", re.I,
)
_BOUND = re.compile(
    r"[<>=≤≥±]\s*[−+-]?\s*\d|\d(?:\.\d+)?\s*%|\b(?:at least|at most|below|above|under|over|up to)\s+\d"
    r"|(?:低于|高于|不少于|不超过|至少|至多)\s*\d", re.I,
)
_UNSAFE = re.compile(
    r"\n\s*\n|\[\s*\d+[\d, –-]*\]|\[\s*Source passage\b|\(\s*refs?\.?\s*\d|"
    r"(?m:^\s*(?:[•●◆]|[-*+]\s|(?:Fig(?:ure)?\.?|Table)\s+\d+[:.]|[A-Z]\.\s+))", re.I,
)
_SKIP = ("local_excerpt_joined", "local_excerpt_gaps", "local_phrase_match", "local_table_row", "structured_kind",
         "citation_plan_evidence_quote", "local_companion_of", "local_page_context_of",
         "excerpt_left_clipped", "excerpt_right_clipped")


def _plain(meta: dict) -> bool:
    # A plain-text paragraph can lack pagination altogether. A partially
    # identified page or an actual range cannot establish a common page.
    return bool(meta.get("source_path") and meta.get("chunk_id")
                and meta.get("evidence_ready") is not False and not any(meta.get(k) for k in _SKIP)
                and (single_page(meta) or ("page_start" not in meta and "page_end" not in meta)))


def _safe(text: str) -> bool:
    return not (BLOCK_BOUNDARY.search(text) or _UNSAFE.search(text) or bibliography_fragment(text)
                or title_or_ticks(text) or detached_cells(text))


def focus_sentence(hit: dict, raw: str) -> str:
    """Recheck the actual source on replay. No gaps, interpolations or implicit page numbers."""
    meta = hit.get("meta") or {}
    n = meta.get("local_excerpt_sentence")
    if type(n) is not int or raw != meta.get("local_evidence_excerpt") or not 0 < len(raw) <= MAX_PAIRED_PREVIEW:
        return ""
    paired = len(raw) > MAX_PREVIEW
    if paired:
        if displayed_excerpt(raw, meta) != raw or meta.get("local_excerpt_gaps"):
            return ""
        meta = {**meta, "local_excerpt_joined": False}
    if not _plain(meta) or raw not in str(hit.get("text") or "") or not _safe(raw):
        return ""
    parts = [p.strip() for p in SENTENCE_SPLIT.split(raw) if p.strip()]
    if paired and len(parts) != 2:
        return ""
    if 2 <= len(parts) <= 3 and 1 <= n <= len(parts) and all(_STOP.search(p.strip()) for p in parts):
        return parts[n - 1]
    return ""


def selection_passage(hit: dict) -> dict:
    """Context must not cast an extra vote for a different question or source."""
    meta = hit.get("meta") or {}
    if not meta.get("local_excerpt_sentence"):
        return hit
    seed = focus_sentence(hit, str(meta.get("local_evidence_excerpt") or ""))
    if not seed:
        return hit
    original = {**meta, "local_evidence_excerpt": seed}
    original.pop("local_excerpt_sentence")
    original.pop("local_excerpt_joined", None)
    return {**hit, "meta": original}


def _linked(before: str, after: str) -> bool:
    if _REFERENCE.search(after) or _SEQUENCE.search(after):
        return True
    # Generic words such as "dataset" are deliberately weak in ranking.
    # A repeated, definite noun may still tie a result to its setup.
    if not _REFER.search(after):
        return False
    left, right = set(_words(before)), set(_words(after))
    return bool(_SUPPORT & left & right or "data" in right and _COLLECTION & left)


def _extend(hit: dict, wanted: set[str]) -> dict:
    meta = hit.get("meta") or {}
    seed = str(meta.get("local_evidence_excerpt") or "")
    if (not 15 <= len(seed) < MAX_PREVIEW - 15 or not _plain(meta) or not _STOP.search(seed)
            or bibliography_heading(hit) or not _safe(seed) or meta.get("local_excerpt_sentence")):
        return hit
    text = str(hit.get("text") or "")[:32_000]
    start = text.find(seed)
    if start < 0 or text.find(seed, start + 1) >= 0:
        return hit
    # Consider only the immediate neighbors inside this paragraph. Keeping
    # source offsets means the quote and the reader always see the same text.
    bounds = []
    pos = 0
    for m in SENTENCE_SPLIT.finditer(text):
        bounds.append((pos, m.start()))
        pos = m.end()
        if pos > start + MAX_PREVIEW:
            break
    bounds.append((pos, len(text)))
    current = next((j for j, (left, right) in enumerate(bounds)
                    if left <= start < right and text[left:right].strip() == seed), None)
    if current is None:
        return hit
    main = distinctive_terms(seed)
    options = []
    for j in (current - 1, current + 1):
        if not 0 <= j < len(bounds):
            continue
        a, b = bounds[j]
        neighbor = text[a:b].strip()
        left, right = min(a, start), max(b, start + len(seed))
        if right - left > MAX_PAIRED_PREVIEW or not 15 <= len(neighbor) <= MAX_PREVIEW or not _STOP.search(neighbor):
            continue
        if not _safe(text[left:right]) or neighbor == seed:
            continue
        terms = distinctive_terms(neighbor)
        shared = main & terms
        if right - left > MAX_PREVIEW:
            # A numerical restriction may precede its interpretation. Use
            # the existing two-sentence allowance only for the same subject,
            # with the second sentence explicitly continuing the first.
            after = seed if j < current else neighbor
            if (single_page(meta) and len(shared & wanted) >= 2 and _BOUND.search(neighbor)
                    and (_REFERENCE.search(after) or _FOLLOW_UP.search(after))):
                excerpt = text[left:right].strip()
                combined = {**hit, "meta": {**meta, "local_evidence_excerpt": excerpt, "local_excerpt_joined": True,
                                            "local_excerpt_sentence": 2 if j < current else 1}}
                if focus_sentence(combined, excerpt) == seed:
                    return combined
            continue
        linked = _linked(neighbor, seed) if j < current else _linked(seed, neighbor)
        qualification = bool(_LIMIT.search(neighbor))
        overlap = len(terms & wanted)
        if not (linked or shared or overlap or qualification):
            continue
        # Simple sequencing ("we also ...") can fill spare space but
        # must not outrank an explanation with actual terms in common.
        reference = _REFERENCE.search(seed if j < current else neighbor)
        score = 4 * qualification + 3 * bool(reference) + min(3, len(shared)) + min(3, overlap)
        options.append((score, left, right))
    if not options:
        return hit
    left, right = start, start + len(seed)
    for _, a, b in sorted(options, reverse=True):
        if max(right, b) - min(left, a) <= MAX_PREVIEW:
            left, right = min(left, a), max(right, b)
    position = 2 if left < start else 1
    if left == start or right == start + len(seed):
        # A short clarification may itself introduce a following count or
        # exception. Look only one sentence farther, never across a gap.
        direction = 1 if left == start else -1
        j = current + 2 * direction
        if 0 <= j < len(bounds):
            a, b = bounds[j]
            neighbor = text[a:b].strip()
            lo, hi = min(a, left), max(b, right)
            if hi - lo <= MAX_PREVIEW and len(neighbor) >= 15 and _STOP.search(neighbor) and _safe(text[lo:hi]):
                near_start, near_end = bounds[j - direction]
                adjacent = text[near_start:near_end].strip()
                linked = _linked(adjacent, neighbor) if direction > 0 else _linked(neighbor, adjacent)
                if neighbor not in (seed, adjacent) and (linked or (main | wanted) & distinctive_terms(neighbor)):
                    left, right = lo, hi
                    position += int(direction < 0)
    excerpt = text[left:right].strip()
    expanded = {**hit, "meta": {**meta, "local_evidence_excerpt": excerpt, "local_excerpt_sentence": position}}
    return expanded if focus_sentence(expanded, excerpt) == seed else hit


def retain_context(query: str, hits: list[dict]) -> list[dict]:
    if not hits or len(query) > 1600 or numbered_labels(query):
        return hits
    wanted = distinctive_terms(query)
    return [_extend(h, wanted) for h in hits]
