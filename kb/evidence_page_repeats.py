"""Keep one complete statement visible when the same page was also recovered from PDF text."""
from __future__ import annotations

import re
from collections.abc import Callable

from kb.evidence_coverage import bibliography_fragment
from kb.evidence_questions import _words
from kb.excerpt_boundaries import MAX_PREVIEW, numbered_labels, single_page
from kb.retrieval_source_scope import source_path_key


def _layout_key(text: str) -> str:
    # Ignore only inner parenthesis padding and spaces around a single
    # letter in a hyphenated label. Keep signs, case, numbers and word breaks.
    text = re.sub(r"(?<=\() +| +(?=\))", "", text)
    return re.sub(r"([a-z]{3,}-) *([^\W\d_]) +(?=[a-z]{4,}\b)", r"\1\2", text)


def _literal(hit: dict, preview: Callable[[dict], str]) -> str:
    m = hit.get("meta") or {}
    text = m.get("local_evidence_excerpt")
    if (not single_page(m) or m.get("evidence_ready") is False or m.get("structured_kind")
            or m.get("local_companion_of") or m.get("local_phrase_match") or m.get("citation_plan_evidence_quote")
            or m.get("local_excerpt_joined") or m.get("local_table_row")
            or m.get("excerpt_left_clipped") or m.get("excerpt_right_clipped")
            or not isinstance(text, str) or not 80 <= len(text) <= MAX_PREVIEW
            or "\n" in text or text.startswith(("#", "|", "!", "<")) or text not in str(hit.get("text") or "")
            or bibliography_fragment(text)):
        return ""
    literal = " ".join(text.split())
    return literal if literal.rstrip(" :;,.。；：") == preview(hit) else ""


def replace_page_repeat(
    query: str, hits: list[dict], selected: list[tuple[int, dict]], preview: Callable[[dict], str] | None,
) -> list[tuple[int, dict]]:
    """Reuse at most one display position, leaving every original hit and citation ID intact."""
    if not preview or not 4 < len(hits) <= 6 or [i for i, _ in selected] != [1, 2, 3, 4]:
        return selected
    if any(not isinstance(h, dict) or not isinstance(h.get("meta"), dict) for h in hits):
        return selected
    if any(h["meta"].get("local_companion_of") or h["meta"].get("local_table_row") for h in hits):
        return selected
    pages = [h["meta"].get("page_start") for h in hits[:4]]
    if not any(page and page in pages[:i] for i, page in enumerate(pages) if i >= 2):
        return selected
    prompt = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0]
    if numbered_labels(prompt) or len(re.findall(r"[?？]", prompt)) > 1:
        return selected
    paths = [source_path_key(h["meta"].get("source_path")) for h in hits]
    if not paths[0] or len(set(paths)) != 1:
        return selected
    quotes = [_literal(hit, preview) for hit in hits[:4]]
    keys = [_layout_key(q) for q in quotes]
    for i in (3, 2):
        if not keys[i] or not any(pages[i] == pages[j] and keys[i] == keys[j] for j in range(i)):
            continue
        terms = set(_words(prompt))
        matched = terms.intersection(_words(quotes[i]))
        for rank, hit in enumerate(hits[4:], 5):
            extra = _literal(hit, preview)
            if not extra or _layout_key(extra) in keys:
                continue
            relevant = terms.intersection(_words(extra))
            if len(relevant) >= 2 and relevant & matched:
                return [*selected[:i], (rank, hit), *selected[i + 1:]]
    return selected
