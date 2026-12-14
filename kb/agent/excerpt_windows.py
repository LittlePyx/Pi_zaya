"""Short local excerpts. The cited interval always remains one unmodified source substring."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from kb.excerpt_boundaries import (
    BLOCK_BOUNDARY, ELLIPSIS, MAX_BINDING, MAX_PAIRED_PREVIEW, MAX_PREVIEW, SENTENCE_SPLIT, measurement_window, safe_gap,
)
from kb.multi_evidence_retrieval import _MEASUREMENT, _MEASURE_TYPES, _RANGE, _facets, _words

_NUMBER = re.compile(r"(?<![\w.])(?<![A-Za-z]-)\d+(?:[.,]\d+)*(?![\w.]\d)")
_CITATION = re.compile(
    r"\[\s*\d+(?:[,\s–-]+\d+)*\s*\]|\b(?:figure|fig|table|eq|section|sec)\.?\s*\d+(?:\.\d+)*"
    r"|\b(?:19|20)\d{2}[a-z]?\b|^\s*\d+(?:\.\d+){2,}\s+", re.I,
)
_ANSWER = re.compile(
    r"\b(?:set|obtain\w*|achieve\w*|found|used?|trained?|choose|chosen|measur\w*|"
    r"employ\w*|resulted|reach\w*|report\w*|because|therefore|allows?|ensures?)\b|采用|达到|测得|由于|因此",
    re.I,
)
_UNITS = re.compile(r"(?i:\b(?:step|epoch|batch|size|weight|ratio|count|delay|error|width|scale|value|default|decay)\b)|取值|多远|设置|初始")


@dataclass(frozen=True)
class _Sentence:
    start: int
    end: int
    scores: tuple[float, ...]
    numbers: bool
    repeated: bool
    clipped: tuple[bool, bool]

    @property
    def best(self) -> float:
        primary = max(self.scores)
        return primary + (sum(self.scores) - primary) * 0.3


def _span(text: str, items: list[_Sentence], *, paired: bool) -> dict | None:
    items = sorted(items, key=lambda s: s.start)
    start, end = items[0].start, items[-1].end
    if end - start > MAX_BINDING:
        return None
    window = {"local_evidence_excerpt": text[start:end], "local_excerpt_joined": True}
    size = end - start
    omissions = []
    for left, right in zip(items, items[1:]):
        gap = text[left.end:right.start]
        if not gap.strip():
            continue
        if not safe_gap(gap):
            return None
        omissions.append((left.end - start, right.start - start))
        size += len(ELLIPSIS) - len(gap)
    if omissions:
        window["local_excerpt_gaps"] = [list(pair) for pair in omissions]
    return window if size <= (MAX_PAIRED_PREVIEW if paired else MAX_PREVIEW) else None


class ExcerptFocus:
    """Score support for each subquestion within each candidate sentence."""

    def __init__(self, query: str):
        self.facets = [
            (set(terms), set(zip(terms, terms[1:])), quantity or bool(_UNITS.search(" ".join(terms))),
             [pattern for kinds, pattern in _MEASURE_TYPES if kinds.intersection(terms)])
            for terms, quantity in _facets(query)
        ]
        self.wanted = set().union(*(terms for terms, *_ in self.facets))
        self.direct = set(_words(query))
        self.identifiers = {w for w in self.direct if re.search(r"[a-z].*\d", w)}
        self.subjects = {w.lower() for w in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", query)
                         if any(c.isupper() for c in w[1:]) or query.count(w) > 1}

    def _sentence(self, text: str, start: int, end: int, seen: set[str], clipped: tuple[bool, bool]) -> _Sentence | None:
        sentence = text[start:end]
        if not 10 <= len(sentence) <= MAX_PREVIEW or BLOCK_BOUNDARY.search(sentence):
            return None
        plain = _CITATION.sub("", sentence)
        words = _words(plain)
        matched = self.wanted.intersection(words)
        if not matched:
            return None
        pairs = set(zip(words, words[1:]))
        numbers = _NUMBER.findall(plain)
        measured = bool(_MEASUREMENT.search(plain) or _RANGE.search(plain))
        declarative = bool(_ANSWER.search(plain))
        quality = 0.72 if len(numbers) >= 9 and not declarative else 1.0
        if any(clipped):
            quality *= 0.9
        if not numbers and re.search(r"\b(?:fig(?:ure)?\.?|table)\s+\d", sentence, re.I):
            quality *= 0.6
        scores = []
        for terms, phrases, quantity, measures in self.facets:
            overlap = terms & matched
            if not overlap:
                scores.append(0.0)
                continue
            value = len(overlap) + 1.6 * len(phrases & pairs)
            direct = self.direct & overlap
            if not direct and any(word.isascii() for word in terms & self.direct):
                value *= 0.6
            if overlap <= self.subjects:
                value *= 0.4
            if direct & self.identifiers:
                value += 2
            if len(overlap) > 1:
                value += 0.6 * sum(words.count(w) > 1 for w in overlap)
            if any(pattern.search(plain) for pattern in measures):
                value += 3
            elif numbers and quantity:
                value += 3.2 if measured else 2.0
            elif numbers:
                value += 0.65
            if declarative:
                value += 0.55
            scores.append(quality * value / math.sqrt(max(2, len(terms))))
        return _Sentence(start, end, tuple(scores), bool(numbers), " ".join(sentence.split()) in seen, clipped)

    def _paired_measurements(self, text: str, first: _Sentence, second: _Sentence) -> bool:
        """The same quantity is reported under two different queried conditions."""
        if not first.numbers or not second.numbers or min(first.best, second.best) < 2:
            return False
        a = self.direct.intersection(_words(text[first.start:first.end]))
        b = self.direct.intersection(_words(text[second.start:second.end]))
        if len(a & b) < 2 or not a - b or not b - a:
            return False
        # A unit in the first sentence can inflate both facet scores. Count
        # distinct terms that occur only on their own side of the comparison.
        return any((a - b) & (left - right) and (b - a) & (right - left)
                   for left, *_ in self.facets for right, *_ in self.facets)

    def select(self, text: str, seen: set[str], *, same_page: bool) -> dict | None:
        text = text[:32_000]
        start = 0
        candidates = []
        for boundary in [*SENTENCE_SPLIT.finditer(text), None]:
            end = boundary.start() if boundary else len(text)
            value = text[start:end].strip()
            if value:
                offset = text.index(value, start, end)
                last = max(0, len(value) - MAX_PREVIEW)
                for pos in [*range(0, last, MAX_PREVIEW // 2), last]:
                    a, b = pos, min(len(value), pos + MAX_PREVIEW)
                    if pos and (space := value.find(" ", pos, pos + 36)) >= 0:
                        a = space + 1
                    if b < len(value) and (space := value.rfind(" ", b - 36, b)) > a:
                        b = space
                    a, b = measurement_window(value, a, b, MAX_PREVIEW)
                    clipped = (a > 0, b < len(value))
                    if item := self._sentence(text, offset + a, offset + b, seen, clipped):
                        candidates.append(item)
            if boundary:
                start = boundary.end()
        if not candidates:
            return None
        # Never replace a strong exact quote with a duplicate from the next overlapping chunk.
        candidates.sort(key=lambda s: (s.best * (0.35 if s.repeated else 1), -abs(s.end - s.start - 145)), reverse=True)
        lead = candidates[0]
        result = {"local_evidence_excerpt": text[lead.start:lead.end],
                  "excerpt_left_clipped": lead.clipped[0], "excerpt_right_clipped": lead.clipped[1]}
        if not same_page or any(lead.clipped):
            return result
        # Add only information that improves the strongest support for a
        # subquestion. Keep all offsets in one continuous, page-local interval.
        chosen = [lead]
        scores = lead.scores
        for _ in range(min(2, len(self.facets) - 1)):
            best_gain = 0.0
            next_item = None
            gaps = len(result.get("local_excerpt_gaps", []))
            for other in candidates[1:12]:
                if other in chosen or other.repeated or any(other.clipped):
                    continue
                if not other.numbers and not any(s.numbers for s in chosen):
                    continue
                gains = [max(0, b - a) for a, b in zip(scores, other.scores)]
                paired = len(chosen) == 1 and self._paired_measurements(text, lead, other)
                if not any(gains) and not paired:
                    continue
                proposed = _span(text, [*chosen, other], paired=paired)
                if not proposed:
                    continue
                penalty = 0.65 if len(proposed.get("local_excerpt_gaps", [])) > gaps else 0.25
                gain = sum(gains) - penalty + (0.75 if paired else 0)
                if gain > best_gain:
                    next_item, best_gain, result = other, gain, proposed
            if not next_item:
                break
            chosen.append(next_item)
            scores = tuple(max(a, b) for a, b in zip(scores, next_item.scores))
        return result
