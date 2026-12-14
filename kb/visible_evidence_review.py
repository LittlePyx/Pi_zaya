"""Explain lexical coverage of verified visible excerpts without inferring entailment."""
from __future__ import annotations

import re
from dataclasses import dataclass

from kb.evidence_coverage import _BROAD, _REFERENCE, excerpt_cues
from kb.evidence_fields import parameter_support, requested_fields
from kb.evidence_questions import QuestionPart, _MEASURE_TYPES, _words, concepts, question_parts, settings
from kb.excerpt_boundaries import ELLIPSIS, SENTENCE_SPLIT

_NEGATIVE = re.compile(
    r"\b(?:not|no|never|cannot|without|failed|fails|except|unavailable|unknown|unclear)\b|n['’]t\b|"
    r"未|不能|不可|没有|无显著|不适用|尚无|无法|不确定", re.I,
)
_DIMENSIONS = frozenset({"frequency", "duration", "latency", "distance", "wavelength", "temperature", "delay",
                         "percentage", "fraction", "percent", "频率", "温度", "距离", "时延", "波长"})
_FILLER = _BROAD | {"one", "much", "many", "measured", "measure", "test", "experiment", "estimate", "main",
                    "give", "under", "explained", "asked", "during", "specifically", "available", "分别", "采用"}


@dataclass(frozen=True)
class VisibleExcerpt:
    anchor: str
    text: str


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
    if part.numeric or _DIMENSIONS & part.keywords:
        if not cue.number:
            return 1, cue.score, "value"
        fields = requested_fields(part)
        if fields and parameter_support(fields, text) < len(fields):
            return 1, cue.score, "value"
        for kinds, pattern in _MEASURE_TYPES:
            if _DIMENSIONS & kinds & part.keywords and not pattern.search(text):
                return 1, cue.score, "unit"
    # Require a real topic, not a name, article number or unit alone. Local
    # bilingual cues can match English even when CJK n-grams do not.
    literal = {w for w in requested if w.isascii() and not w.isdecimal()}
    if literal and (not literal & words or len(literal & words) * 2 < len(literal)):
        return 1, cue.score, "terms"
    if not literal and not any(not w.isdecimal() for w in present - named):
        return 1, cue.score, "terms"
    return 2, cue.score, ""


def review_visible_excerpts(prompt: str, excerpts: list[VisibleExcerpt]) -> list[dict]:
    """Return only original subquestion labels and canonical clickable anchors."""
    parts = question_parts(prompt)
    if not parts:
        return []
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
        label = " ".join(part.text.split()).strip(" ,，")
        result.append({
            "question": label if len(label) <= 180 else label[:179] + "…",
            "status": ("missing", "partial", "matched")[level],
            "reason": reason,
            "anchors": [anchor for anchor in matches if scores[anchor][0] == level][:2],
        })
    return result
