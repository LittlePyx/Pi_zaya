"""Keep several answers from the same paragraph in one literal citation."""
from __future__ import annotations

import re

from kb.evidence_excerpt_cues import bibliography_heading, fixed_selection
from kb.evidence_page_spans import PageSpan
from kb.excerpt_boundaries import MAX_PREVIEW, SENTENCE_SPLIT, displayed_excerpt, single_page

from .excerpt_context import after_heading, prose_ranges
from .paragraph_context import _STOP, _safe

_DIVIDER = re.compile(
    r"(?im)^[ \t]*\*{0,2}(?:(?:fig(?:ure)?\.?|table|图|表)\s*(?:S?\d+[a-z]?|[IVX]+)[.:：．]"
    r"|(?:\d+(?:\.\d+)*\.?\s+)?(?:methods?|results?|discussion|experiments?|evaluation metrics|"
    r"(?:training|testing|validation|experimental) (?:setup|details)|implementation details|"
    r"ablation study|references|实验方法|实验结果|参考文献)[.:：。]?\*{0,2}\s*$)"
)


def combine_spans(hit: dict, spans: list[PageSpan], original: str) -> PageSpan | None:
    """Return the smallest replayable interval covering all answers, or decline the change.

    The caller pins this interval to the original chunk. Multiple sentences also
    require local_excerpt_joined on the preview so the reader keeps every sentence.
    """
    meta = hit.get("meta") or {}
    if (not spans or not single_page(meta) or fixed_selection(hit) or bibliography_heading(hit)
            or "printed_equation_tag" in meta or any(meta.get(key) for key in (
                "local_excerpt_gaps", "local_excerpt_sentence", "excerpt_left_clipped", "excerpt_right_clipped",
            ))):
        return None
    text = str(hit.get("text") or "")
    bounds = list(spans)
    if "_page_span" in hit:
        bounds.append(hit["_page_span"])
    for quote in (original, meta.get("local_evidence_excerpt")):
        if quote:
            if not isinstance(quote, str) or text.count(quote) != 1:
                return None
            pos = text.index(quote)
            bounds.append(PageSpan(pos, pos + len(quote)))
    if any(not isinstance(s, PageSpan) or type(s.start) is not int or type(s.end) is not int
           or not 0 <= s.start < s.end <= len(text) for s in bounds):
        return None
    start, end = min(s.start for s in bounds), max(s.end for s in bounds)
    if end - start > MAX_PREVIEW:
        return None
    raw = text[start:end]
    if not _safe(raw) or text.count(raw) != 1 or re.search(r"\s\|\s", raw):
        return None

    # Splitting the slice alone would accept a prefix that stops at a decimal
    # point or a suffix that drops the subject or a qualifying negation.
    starts, ends = set(), set()
    for a, b in prose_ranges(text):
        if a >= end:
            break
        if b <= start:
            continue
        part = text[a:b].strip()
        if not part:
            continue
        stop = a + len(text[a:b].rstrip())
        starts.add(stop - len(after_heading(part)))
        ends.add(stop)
    if any(s.start not in starts or s.end not in ends for s in bounds):
        return None
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(raw) if s.strip()]
    if not sentences or any(not _STOP.search(s) or _DIVIDER.search(s) for s in sentences):
        return None
    if len(sentences) > 1:
        bound = {**meta, "local_evidence_excerpt": raw, "local_excerpt_joined": True}
        if displayed_excerpt(raw, bound) != raw:
            return None
    return PageSpan(start, end)
