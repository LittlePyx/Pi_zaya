"""Choose an extractive, source-bound preview for offline evidence turns."""

from __future__ import annotations

import re

from kb.evidence_term_mapping import evidence_alignment_tokens
from kb.multi_evidence_retrieval import excerpt_relevance
from kb.retrieval_source_scope import source_path_key
from kb.retrieval_terms import literal_term_pattern

# Look behind the whitespace for the abbreviation including its dot. The match includes the
# whitespace only, so punctuation remains in the quoted source text.
SENTENCE_SPLIT = re.compile(
    r"(?<!\bref\.)(?<!\brefs\.)(?<!\bFig\.)(?<!\bFigs\.)(?<!\bEq\.)(?<!\bEqs\.)(?<!\bTab\.)(?<!\bSec\.)"
    r"(?<!\bet al\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\bcf\.)(?<!\bNo\.)"
    r"(?<=[.!?])\s+|(?<=[。！？])\s*|\n\s*\n", re.I,
)
_STOP = {"how", "what", "when", "which", "where", "why", "show", "does", "paper", "study", "using", "used", "compare"}


def local_evidence_quote(hit: dict) -> str:
    """Use the same source window for sentence selection, storage and replay."""
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    excerpt = meta.get("citation_plan_evidence_quote") or meta.get("local_evidence_excerpt")
    return str(excerpt or hit.get("text") or "")[:900]


def passage_body(text: str) -> str:
    """A matching heading alone is insufficient to quote the adjacent prose."""
    return re.sub(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+[^\n]*$", "\n", text[:32_000])


def _preview(sentence: str, position: int, limit: int = 340) -> tuple[str, bool, bool]:
    if len(sentence) <= limit:
        return sentence, False, False
    start = min(max(position - limit // 3, 0), len(sentence) - limit)
    if start and (space := sentence.find(" ", start, min(start + 45, position))) >= 0:
        start = space + 1
    end = start + limit
    if end < len(sentence) and (space := sentence.rfind(" ", end - 45, end)) > position:
        end = space
    return sentence[start:end].strip(), start > 0, end < len(sentence)


def prepare_local_passages(
    hits: list[dict], query: str, variants: list[str], aliases: list[str], *, exact_lookup: bool = False,
) -> list[dict]:
    """Prefer whole queried phrases before term overlap, retaining original citation order."""
    focus = {q.strip().casefold() for q in (query, *aliases) if q.strip()}
    phrases = {q: literal_term_pattern(q, passage=True) for q in focus.union(t.strip().casefold() for t in variants)
               if 2 <= len(q) <= 120}
    terms = {t for t in evidence_alignment_tokens(" ".join([query, *variants, *aliases]))
             if len(t) >= 3 and t not in _STOP}
    relevance = None if exact_lookup else excerpt_relevance(query)
    seen: dict[str, set[str]] = {}
    matched = []
    result = []
    for hit in hits:
        meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
        if meta.get("citation_plan_evidence_quote"):
            result.append(hit)
            if any(p.search(str(meta["citation_plan_evidence_quote"])) for t, p in phrases.items() if t in focus):
                matched.append(hit)
            continue
        source = source_path_key(meta.get("source_path"))
        earlier = seen.get(source)
        best = alternate_score = (0, 0, 0, 0)
        chosen = alternate = None
        body = passage_body(str(hit.get("text") or ""))
        for sentence in SENTENCE_SPLIT.split(body):
            sentence = sentence.strip()
            if len(sentence) < 10 or sentence.startswith(("#", "<!--", "![", "|", "$$")):
                continue
            low = sentence.casefold()
            exact = {term: found.start() for term, pattern in phrases.items() if (found := pattern.search(sentence))}
            direct = [pos for term, pos in exact.items() if term in focus]
            overlap = terms & evidence_alignment_tokens(sentence)
            if not exact and not overlap:
                continue
            focus_score = relevance(sentence) if relevance else 0
            local_score = len(overlap) + focus_score
            score = (int(bool(direct)), len(exact), local_score, -abs(len(sentence) - 145))
            consider_alternate = earlier and focus_score >= 2 and score > alternate_score
            if score <= best and not consider_alternate:
                continue
            offset = min(direct or exact.values()) if exact else min((low.index(t) for t in overlap if t in low), default=0)
            quote, left, right = _preview(sentence, offset)
            candidate = {**meta, "local_evidence_excerpt": quote, "excerpt_left_clipped": left, "excerpt_right_clipped": right}
            if score > best:
                best, chosen = score, candidate
            if consider_alternate and " ".join(quote.split()) not in earlier:
                alternate_score, alternate = score, candidate
        # For overlapping chunks keep the strongest result unless it repeats
        # an earlier quote and another sentence meets the same phrase tier.
        if (chosen and earlier and " ".join(chosen["local_evidence_excerpt"].split()) in earlier
                and alternate and best[:2] == alternate_score[:2]):
            chosen = alternate
        if chosen and best[0]:
            chosen["local_phrase_match"] = True
            matched.append({**hit, "meta": chosen})
        if chosen and source and relevance:
            seen.setdefault(source, set()).add(" ".join(chosen["local_evidence_excerpt"].split()))
        result.append({**hit, "meta": chosen} if chosen else hit)
    # A whole-query glossary lookup needs the queried concept, not a loose
    # match on one word of its translation. Keep the normal ranking otherwise.
    return matched if exact_lookup else result
