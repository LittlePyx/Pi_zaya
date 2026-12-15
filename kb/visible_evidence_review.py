"""Explain lexical coverage of verified visible excerpts without inferring entailment."""
from __future__ import annotations

import re
from dataclasses import dataclass

from kb.evidence_coverage import _BROAD, _REFERENCE, excerpt_cues
from kb.evidence_fields import parameter_support, requested_fields
from kb.evidence_questions import DIMENSIONS, QuestionPart, _MEASURE_TYPES, _words, concepts, question_parts, settings
from kb.excerpt_boundaries import ELLIPSIS, SENTENCE_SPLIT
from kb.retrieval_source_scope import source_path_key

_NEGATIVE = re.compile(
    r"\b(?:not|no|never|cannot|without|failed|fails|except|unavailable|unknown|unclear)\b|n['’]t\b|"
    r"未|不能|不可|没有|无显著|不适用|尚无|无法|不确定", re.I,
)
_FILLER = _BROAD | {"one", "much", "many", "measured", "measure", "test", "experiment", "estimate", "main",
                    "give", "under", "explained", "asked", "during", "specifically", "available", "分别", "采用"}


@dataclass(frozen=True)
class VisibleExcerpt:
    anchor: str
    text: str
    rank: int = 0


def named_measurements(prompt: str, hits: list[dict], previews: dict[int, str]) -> set[int]:
    """Break display ties only. A heading cannot establish support for a claim."""
    parts = question_parts(prompt)
    if not parts or len(parts[0].names) != 1 or re.search(
        r"\b(?:vs\.?|versus|compar\w*|contrast\w*|other|different)\b|比较|对照|对比|另一|不同", prompt, re.I,
    ):
        return set()
    name, = parts[0].names
    if len(name) < 4 or any((p.names or p.context) != (name,) for p in parts):
        return set()
    sources, owners = {}, set()
    for rank, hit in enumerate(hits, 1):
        meta = hit.get("meta") or {}
        path = source_path_key(meta.get("source_path"))
        if not path or meta.get("local_phrase_match") or meta.get("evidence_ready") is False:
            return set()
        if rank in previews and any(meta.get(k) for k in (
            "citation_plan_evidence_quote", "local_companion_of", "local_page_context_of",
        )):
            return set()
        sources[rank] = path
        # Use a complete title or its standalone name before a colon. PDF
        # small capitals can split a single uppercase identifier into runs.
        title = str(meta.get("heading_path") or "").partition(" / ")[0]
        label = re.split("[:：]", title, maxsplit=1)[0].strip()
        if label.isupper():
            label = "".join(label.split())
        if label.casefold() == name:
            owners.add(path)
    if len(owners) != 1 or len(set(sources.values())) < 2:
        return set()
    preferred = set()
    for rank, text in previews.items():
        if sources.get(rank) not in owners:
            continue
        # Require independent measurements for multiple parts, with all
        # requested conditions visible. Never read hidden chunk text here.
        cues = excerpt_cues(parts, text)
        observed = settings(text)
        supporting = {
            c.sentence for p, c in zip(parts, cues)
            if c.number and (c.value or (c.condition and c.score >= 6)) and len(c.terms) >= 2
            and p.conditions <= observed and not _NEGATIVE.search(c.sentence)
        }
        if len(supporting) >= 2:
            preferred.add(rank)
    return preferred


def _check(part: QuestionPart, text: str) -> tuple[int, float, str]:
    """Never combine a value, a condition or an owner from different sentences."""
    cue, = excerpt_cues([part], text)
    present = cue.terms - _FILLER
    if not present:
        return 0, 0, "absent"
    named = {term for name in (*part.names, *part.context) for term in _words(name)}
    words = set(concepts(_words(text)))
    requested = set(part.direct) - named - _FILLER
    # A shared experimental phase alone gives no clue to the requested topic.
    if part.conditions and requested and not any(not settings(w) for w in present - named):
        if any(not settings(w) for w in requested):
            return 0, 0, "absent"
    if not present - named and requested:
        return 1, cue.score, "terms"
    if named and not all(re.search(r"(?<![a-z0-9-])" + re.escape(name) + r"(?![a-z0-9-])", text, re.I)
                         for name in (*part.names, *part.context)):
        return 1, cue.score, "subject"
    if _NEGATIVE.search(text):
        return 1, cue.score, "qualification"
    if not part.conditions <= settings(text):
        return 1, cue.score, "condition"
    quantities = re.findall(r"(?<![\w.-])\d+(?:[.,]\d+)*%?(?![\w-])", part.text)
    if any(not re.search(r"(?<![\d.])" + re.escape(n) + r"(?!\d|\.\d)", text) for n in quantities):
        return 1, cue.score, "value"
    if part.asks_for_value:
        if not cue.number:
            return 1, cue.score, "value"
        fields = requested_fields(part)
        if fields and parameter_support(fields, text) < len(fields):
            return 1, cue.score, "value"
        for kinds, pattern in _MEASURE_TYPES:
            if DIMENSIONS & kinds & part.keywords and not pattern.search(text):
                return 1, cue.score, "unit"
    # Require a real topic, not a name, article number or unit alone. Local
    # bilingual cues can match English even when CJK n-grams do not.
    literal = {w for w in requested if w.isascii() and not w.isdecimal()}
    if literal and (not literal & words or len(literal & words) * 2 < len(literal)):
        return 1, cue.score, "terms"
    if not literal and not any(not w.isdecimal() for w in present - named):
        return 1, cue.score, "terms"
    return 2, cue.score, ""


def review_visible_excerpts(
    prompt: str, excerpts: list[VisibleExcerpt], *, hits: list[dict] | None = None,
) -> list[dict]:
    """Return only original subquestion labels and canonical clickable anchors."""
    parts = question_parts(prompt)
    if not parts:
        return []
    favored = named_measurements(prompt, hits, {e.rank: e.text for e in excerpts[:8]}) if hits else set()
    preferred = {e.anchor for e in excerpts if e.rank in favored}
    sentences = [
        (excerpt.anchor, plain)
        for excerpt in excerpts[:8] if excerpt.anchor
        for sentence in SENTENCE_SPLIT.split(excerpt.text[:900].replace(ELLIPSIS, "\n\n"))
        if (plain := _REFERENCE.sub(" ", sentence).strip())
    ]
    result = []
    for part in parts:
        scores: dict[str, tuple[int, float, str]] = {}
        for anchor, text in sentences:
            status = _check(part, text)
            if status[:2] > scores.get(anchor, (0, 0, ""))[:2]:
                scores[anchor] = status
        matches = sorted(scores, key=lambda k: scores[k][:2], reverse=True)
        level, _, reason = scores[matches[0]] if matches else (0, 0, "absent")
        if reason == "subject" and preferred:
            matches.sort(key=lambda a: not (a in preferred and scores[a][2] == "subject"))
        label = " ".join(part.text.split()).strip(" ,，")
        result.append({
            "question": label if len(label) <= 180 else label[:179] + "…",
            "status": ("missing", "partial", "matched")[level],
            "reason": reason,
            "anchors": [anchor for anchor in matches if scores[anchor][0] == level][:2],
        })
    return result
