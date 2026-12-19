"""Short local excerpts. The cited interval always remains one unmodified source substring."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from kb.chinese_method_evidence import method_targets
from kb.excerpt_boundaries import (
    BLOCK_BOUNDARY, ELLIPSIS, MAX_BINDING, MAX_PAIRED_PREVIEW, MAX_PREVIEW, SENTENCE_SPLIT, measurement_window, safe_gap,
)
from kb.excerpt_stages import MAX_STAGE_PREVIEW, stage_numbers, stage_series
from kb.evidence_methods import asks_crowd_use, method_answers, method_requests
from kb.evidence_method_statements import declared_roles, requested_role
from kb.evidence_fields import SPLITS, dataset_names, detail_bonus, period_phases, without_references
from kb.evidence_questions import _MEASUREMENT, _MEASURE_TYPES, _RANGE, excerpt_words, concepts, question_parts, settings

from .excerpt_context import (
    adjacent_support, after_heading, caption_request, caption_window, cut_by_object, describes_structure,
    detached_cells, dimensions, named_range, prose_ranges, requests_front_matter, title_or_ticks,
)

_OTHER_RATE = re.compile(
    r"\b(?:(?:bit|frame|sampling|sample|error|dropout)[ ‐-]+rates?|rate[ ‐-]+distortion)\b", re.I,
)
_NUMBER = re.compile(r"(?<![\w.])(?<![A-Za-z]-)\d+(?:[.,]\d+)*(?![\w.]\d)")
_CITATION = re.compile(
    r"\[\s*\d+(?:[,\s–-]+\d+)*\s*\]|\b(?:figure|fig|table|eq|section|sec)\.?\s*\d+(?:\.\d+)*"
    r"|\b(?:19|20)\d{2}[a-z]?\b|^\s*\d+(?:\.\d+){2,}\s+", re.I,
)
_ANSWER = re.compile(
    r"\b(?:set|obtain\w*|achieve\w*|found|used?|trained?|choose|chosen|measur\w*|"
    r"employ\w*|resulted|reach\w*|report\w*|because|therefore|allows?|ensures?|propose[ds]?|replace[ds]?)\b|采用|达到|测得|由于|因此",
    re.I,
)
_UNITS = re.compile(r"(?i:\b(?:step|epoch|batch|size|weight|ratio|count|delay|error|width|scale|value|default|decay)\b)|取值|多远|设置|初始")
_PURPOSE = re.compile(r"\b(?:designed|intended|aims?|built|trained) to [a-z]+\b", re.I)
_PHASE_ACTION = re.compile(r"\bwe (?:pre[ -]?train(?:ed)?|fine[ -]?tuned?)\b", re.I)
_FOLLOW_UP = re.compile(
    r"^(?:(?:for|after|in|with|from|under|using) (?:this|that|these|those|the same)|this (?:is|gives|means)|"
    r"we (?:therefore|thus)|these|therefore|consequently|specifically|respectively|the corresponding)\b|"
    r"^(?:为此|此时|随后|从而|因而|其中|由此|具体来说|相应地)", re.I,
)


@dataclass(frozen=True)
class _Sentence:
    start: int
    end: int
    scores: tuple[float, ...]
    numbers: bool
    repeated: bool
    clipped: tuple[bool, bool]
    direct: frozenset[str]

    @property
    def best(self) -> float:
        primary = max(self.scores)
        return primary + (sum(self.scores) - primary) * 0.3


def _adjacent(text: str, first: _Sentence, last: _Sentence) -> bool:
    gap = text[first.end:last.start]
    return first.end <= last.start and not gap.strip() and gap.count("\n") < 2


def _complete_parenthesis(text: str, lead: _Sentence, candidates: list[_Sentence]) -> _Sentence:
    """When a measurement ends in parentheses, prefer its intact numeric qualifier."""
    if lead.clipped != (False, True) or not lead.numbers or lead.repeated:
        return lead
    if not re.search(r"\([^()]{0,48}\d[^()]{0,32}$", text[lead.start:lead.end]):
        return lead
    for tail in candidates:
        if (tail.clipped != (True, False) or tail.repeated or not lead.direct <= tail.direct
                or not lead.start < tail.start < lead.end < tail.end or tail.start - lead.start > 60):
            continue
        prefix = text[lead.start:tail.start]
        # Only omit a short generic introduction, never a subject name,
        # number, negation, phase or queried term. Both windows overlap.
        if (re.fullmatch(r"(?:It|We|They) (?:obtain|report|reach|achieve|show)(?:s|ed)? [a-z -]*", prefix)
                and safe_gap(prefix) and not settings(prefix)
                and re.fullmatch(r"[^()]{1,50}\)[.!?]", text[lead.end:tail.end])):
            return tail
    return lead


def _span(text: str, items: list[_Sentence], *, paired: bool) -> dict | None:
    items = sorted(items, key=lambda s: s.start)
    start, end = items[0].start, items[-1].end
    if end - start > MAX_BINDING or BLOCK_BOUNDARY.search(text[start:end]):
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
    return window if size <= (MAX_PAIRED_PREVIEW if paired or not omissions else MAX_PREVIEW) else None


def _period_series(text: str, items: list[_Sentence], requested: frozenset[str]) -> dict | None:
    """Keep adjacent, explicitly dated splits together in their original order."""
    group = []
    seen: set[str] = set()
    for item in items:
        sentence = text[item.start:item.end]
        phases = period_phases(sentence) & requested if item.numbers and not any(item.clipped) else set()
        if not phases or item.repeated or (group and not _adjacent(text, group[-1], item)):
            group, seen = [], set()
        if not phases or item.repeated:
            continue
        if phases & seen:
            group, seen = [], set()
        group.append(item)
        seen.update(phases)
        if seen == requested and len(group) > 1:
            if len(set().union(*(dataset_names(text[s.start:s.end]) for s in group))) <= 1:
                return _span(text, group, paired=True)
    return None


def _dataset_pair(text: str, items: list[_Sentence]) -> dict | None:
    """Keep consecutive, explicitly named datasets intact, including a change of heading."""
    previous = None
    for item in items:
        if item.repeated or any(item.clipped):
            continue
        names = dataset_names(text[item.start:item.end])
        if not names:
            continue
        if previous:
            first, prior_names = previous
            if (first.end <= item.start and not text[first.end:item.start].strip()
                    and names - prior_names and prior_names - names):
                if joined := _span(text, [first, item], paired=False):
                    if item.end - item.start < 36:
                        # Include the description after a short heading, if it fits.
                        tail = text[item.end:].lstrip()
                        end = SENTENCE_SPLIT.search(tail)
                        follow = tail[:end.start()] if end else tail
                        extent = len(text) - len(tail) + len(follow)
                        if (10 <= len(follow) <= MAX_PREVIEW and extent - first.start <= MAX_PAIRED_PREVIEW
                                and not BLOCK_BOUNDARY.search(follow) and not dataset_names(follow)):
                            joined["local_evidence_excerpt"] = text[first.start:extent]
                    return joined
        previous = item, names
    return None


class ExcerptFocus:
    """Score support for each subquestion within each candidate sentence."""

    def __init__(self, query: str):
        self.questions = question_parts(query)
        self.method_targets = [(self.questions.index(t.part), t) for t in method_targets(query)]
        self.roles = [requested_role(part) for part in self.questions]
        self.methods = method_requests(query)
        if not any(any(request) or "data" in part.keywords or asks_crowd_use(part)
                   for request, part in zip(self.methods, self.questions)):
            self.methods = []
        self.requested_settings = frozenset().union(*(p.conditions for p in self.questions))
        self.captions = caption_request(self.questions)
        self.stages = tuple(n for p in self.questions for n in stage_numbers(p.text))
        self.dimensions = [dimensions(p.text) for p in self.questions]
        self.requested_dimensions = frozenset().union(*self.dimensions)
        self.include_front_matter = requests_front_matter(query)
        self.include_labels = bool(re.search(
            r"\b(?:authors?|affiliations?|title|byline|labels?|axes|ticks?|conference|venue|workshop)\b|作者|题目|标题|坐标轴", query, re.I,
        ))
        self.compare_datasets = any(re.search(r"\b(?:data ?sets|cohorts)\b|哪些数据集|数据集.{0,5}(?:对比|比较)", part.text, re.I)
                                    for part in self.questions)
        self.facets = [
            (set(part.terms), set(zip(part.terms, part.terms[1:])),
             part.quantity or bool(_UNITS.search(" ".join(part.terms))),
             [pattern for kinds, pattern in _MEASURE_TYPES if kinds.intersection(part.terms)])
            for part in self.questions
        ]
        self.wanted = set().union(*(terms for terms, *_ in self.facets))
        self.keywords = set().union(*(p.keywords for p in self.questions))
        self.direct_words = {term for part in self.questions for term in part.direct}
        self.phrases = [set(zip(part.direct, part.direct[1:])) for part in self.questions]
        self.direct = set(excerpt_words(query))
        self.identifiers = {w for w in self.direct if re.search(r"[a-z].*\d", w)}
        self.subjects = {w.lower() for w in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", query)
                         if any(c.isupper() for c in w[1:]) or query.count(w) > 1}

    def _sentence(
        self, text: str, start: int, end: int, seen: set[str], clipped: tuple[bool, bool], *, same_page: bool = False,
    ) -> _Sentence | None:
        sentence = text[start:end]
        if not 10 <= len(sentence) <= MAX_PREVIEW or BLOCK_BOUNDARY.search(sentence):
            return None
        if detached_cells(sentence):
            return None
        plain = without_references(_CITATION, sentence, "")
        words = excerpt_words(plain)
        matched = self.wanted.intersection(words)
        normalized = concepts(words)
        additional = self.keywords.intersection(normalized)
        dims = (dimensions(plain) & self.requested_dimensions
                if self.requested_dimensions and "=" in plain else frozenset())
        statements = declared_roles(sentence) if any(self.roles) and not any(clipped) else set()
        answers = method_answers(self.questions, self.methods if not any(clipped) else [], plain)
        if same_page and self.method_targets and not any(clipped):
            # Keep a direct account of the method competitive with topic mentions.
            # Use only this sentence and this question's column.
            for index, target in self.method_targets:
                strength = target.score(sentence)
                if not strength:
                    continue
                if (target.names and target.part.conditions and (stage := _PHASE_ACTION.search(sentence))
                        and target.part.conditions & settings(stage[0])
                        and all(name.search(sentence, stage.end()) for name in target.names)):
                    strength += 1
                if re.search(r"目的|目标|作用|用来", target.part.text) and _PURPOSE.search(sentence):
                    strength += 1
                answers[index] = max(answers[index], min(3.5, strength * 0.5))
        if not matched and not additional and not dims and not statements and not any(answers):
            return None
        pairs = set(zip(words, words[1:]))
        numbers = _NUMBER.findall(plain)
        measured = bool(_MEASUREMENT.search(plain) or _RANGE.search(plain))
        declarative = bool(_ANSWER.search(plain))
        quality = 0.72 if len(numbers) >= 9 and not declarative else 1.0
        if not self.include_labels and not declarative and title_or_ticks(sentence):
            return None
        if any(clipped):
            quality *= 0.9
        if not numbers and re.search(r"\b(?:fig(?:ure)?\.?|table)\s+\d", sentence, re.I):
            quality *= 0.6
        scores = []
        for part, (terms, phrases, quantity, measures), normalized_pairs, expected_dims, role, answer in zip(
            self.questions, self.facets, self.phrases, self.dimensions, self.roles, answers,
        ):
            overlap = terms & matched
            # A literal in one question can be a morphological match in
            # another. Count it only once per question, independently.
            related = part.keywords & additional
            if related and overlap:
                related -= frozenset(concepts(tuple(overlap)))
            # The word "rate" alone cannot connect an optimizer question to
            # compression, sampling, or the error rate of another experiment.
            if (overlap == {"rate"} and "learning" in terms
                    and not re.search(r"\brates?\b", _OTHER_RATE.sub("", plain), re.I)):
                overlap = set()
            dim = bool(dims and dims & expected_dims)
            if not overlap and not related and not dim:
                scores.append(4.0 if role in statements else answer)
                continue
            value = len(overlap) + 1.6 * len(phrases & pairs) + (2 if dim else 0)
            direct = self.direct & overlap
            if related:
                value += 1.25 * len(related)
                new_pairs = normalized_pairs.intersection(zip(normalized, normalized[1:]))
                value += 1.5 * sum(a in related or b in related for a, b in new_pairs)
                if related & set(part.direct) and len(_MEASUREMENT.findall(plain)) >= 2:
                    value += 3
            if not direct and not related.intersection(part.direct) and any(word.isascii() for word in terms & self.direct):
                value *= 0.6
            if not related and overlap <= self.subjects:
                value *= 0.4
            if direct & self.identifiers:
                value += 2
            if len(overlap) > 1:
                value += 0.6 * sum(words.count(w) > 1 for w in overlap)
            if any(pattern.search(plain) for pattern in measures):
                value += 3
                if len(direct) >= 2 and part.numeric and phrases & pairs:
                    value += 1
                if len(direct) >= 3 and part.names and any("-" in name and name in plain.casefold() for name in part.names):
                    value += 4
            elif numbers and quantity:
                value += 3.2 if measured else 2.0
            elif numbers:
                value += 0.65
            if declarative:
                value += 0.55
            if len(related) >= 2 and len(related | direct) >= 3:
                value += 1.5
            score = quality * value / math.sqrt(max(2, len(terms)))
            extra = detail_bonus(part, part.keywords.intersection(normalized), plain)
            score += 0.42 * extra + 4 * (role in statements)
            if not any(clipped) and describes_structure(part, plain):
                score += 2
            scores.append(max(score, answer + 0.4 * score))
        if not any(scores):
            return None
        return _Sentence(start, end, tuple(scores), bool(numbers), " ".join(sentence.split()) in seen, clipped,
                         frozenset(self.direct_words.intersection(normalized)))

    def _paired_measurements(self, text: str, first: _Sentence, second: _Sentence) -> bool:
        """The same quantity is reported under two different queried conditions."""
        if not first.numbers or not second.numbers or min(first.best, second.best) < 2:
            return False
        a = self.direct.intersection(excerpt_words(text[first.start:first.end]))
        b = self.direct.intersection(excerpt_words(text[second.start:second.end]))
        if len(a & b) < 2 or not a - b or not b - a:
            return False
        # A unit in the first sentence can inflate both facet scores. Count
        # distinct terms that occur only on their own side of the comparison.
        return any((a - b) & (left - right) and (b - a) & (right - left)
                   for left, *_ in self.facets for right, *_ in self.facets)

    def select(self, text: str, seen: set[str], *, same_page: bool) -> dict | None:
        text = text[:32_000]
        if same_page and self.captions and (caption := caption_window(text, seen, self.captions)):
            # A full stop after the number creates two sentence spans.
            return {"local_evidence_excerpt": caption, "local_excerpt_joined": bool(SENTENCE_SPLIT.search(caption))}
        candidates = []
        for start, end in prose_ranges(text):
            span = text[start:end].rstrip()
            value = span.lstrip() if self.include_front_matter else after_heading(span.lstrip())
            if value:
                offset = start + len(span) - len(value)
                last = max(0, len(value) - MAX_PREVIEW)
                for pos in [*range(0, last, MAX_PREVIEW // 2), last]:
                    a, b = pos, min(len(value), pos + MAX_PREVIEW)
                    if pos and (space := value.find(" ", pos, pos + 36)) >= 0:
                        a = space + 1
                    if b < len(value) and (space := value.rfind(" ", b - 36, b)) > a:
                        b = space
                    a, b = measurement_window(value, a, b, MAX_PREVIEW)
                    clipped = (a > 0, b < len(value) or cut_by_object(text, offset + b))
                    if item := self._sentence(text, offset + a, offset + b, seen, clipped, same_page=same_page):
                        candidates.append(item)

        if not candidates:
            return None
        splits = self.requested_settings & SPLITS
        if same_page and len(splits) > 1 and "year" in self.keywords:
            if period := _period_series(text, candidates, splits):
                return period
        if same_page and self.compare_datasets:
            if pair := _dataset_pair(text, candidates):
                return pair
        # Never replace a strong exact quote with a duplicate from the next overlapping chunk.
        candidates.sort(key=lambda s: (s.best * (0.35 if s.repeated else 1), -abs(s.end - s.start - 145)), reverse=True)
        lead = self._context_lead(text, candidates) if same_page else candidates[0]
        if same_page:
            lead = _complete_parenthesis(text, lead, candidates)
        candidates.remove(lead)
        candidates.insert(0, lead)
        result = {"local_evidence_excerpt": text[lead.start:lead.end],
                  "excerpt_left_clipped": lead.clipped[0], "excerpt_right_clipped": lead.clipped[1]}
        if not same_page or any(lead.clipped):
            return result
        if 2 <= len(self.stages) <= 3 and (
            stages := self._ordered_stages(text, lead, candidates)
        ):
            return stages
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
                gains = [max(0, b - a) for a, b in zip(scores, other.scores)]
                paired = len(chosen) == 1 and self._paired_measurements(text, lead, other)
                continues = self._continuation(text, chosen, other)
                if not any(gains) and not paired and not continues:
                    continue
                proposed = _span(text, [*chosen, other], paired=paired)
                if not proposed:
                    continue
                penalty = 0.65 if len(proposed.get("local_excerpt_gaps", [])) > gaps else 0.25
                gain = sum(gains) - penalty + (1.55 if continues else 0.75 if paired else 0)
                if gain <= 0 and other.direct and any(not a and b for a, b in zip(scores, other.scores)):
                    gain = min(0.12, 0.025 * other.best)
                if gain > best_gain:
                    next_item, best_gain, result = other, gain, proposed
            if not next_item:
                break
            chosen.append(next_item)
            scores = tuple(max(a, b) for a, b in zip(scores, next_item.scores))
        # A result may follow the qualifying sentence in a two-part question.
        # Include the complete reasoning, with no additional elision.
        if len(chosen) == 2 and not result.get("local_excerpt_gaps"):
            for item in candidates[1:12]:
                if item in chosen or item.repeated or any(item.clipped):
                    continue
                if self._continuation(text, chosen, item):
                    if expanded := _span(text, [*chosen, item], paired=False):
                        return expanded
        # Keep a preceding named setup with its parameter values if both fit.
        if len(chosen) <= 2 and any(s.numbers for s in chosen):
            names = {name for p in self.questions for name in p.names}.difference(*(s.direct for s in chosen))
            for item in candidates[1:12]:
                if item.repeated or any(item.clipped) or not names.intersection(item.direct):
                    continue
                if 0 <= min(s.start for s in chosen) - item.end <= 60:
                    if expanded := _span(text, [item, *chosen], paired=False):
                        return expanded
        if len(chosen) <= 2 and not result.get("local_excerpt_gaps"):
            return self._complete_neighbor(text, chosen, candidates) or result
        return result

    def _ordered_stages(self, text: str, lead: _Sentence, candidates: list[_Sentence]) -> dict | None:
        ordered = sorted((s for s in candidates if abs(s.start - lead.start) <= MAX_STAGE_PREVIEW
                          and not s.repeated and not any(s.clipped)), key=lambda s: s.start)
        count = len(self.stages)
        for start in range(len(ordered) - count + 1):
            seq = ordered[start:start + count]
            if lead not in seq or seq[-1].end - seq[0].start > MAX_STAGE_PREVIEW:
                continue
            if any(not _adjacent(text, a, b) for a, b in zip(seq, seq[1:])):
                continue
            sentences = [text[s.start:s.end] for s in seq]
            if stage_series(sentences) != self.stages:
                continue
            if len(set().union(*(dataset_names(value) for value in sentences))) > 1:
                continue
            terms = set(concepts(excerpt_words(" ".join(sentences))))
            if not self.keywords.intersection(terms) - {"first", "second", "third", "phase", "stage", "阶段"}:
                continue
            quote = text[seq[0].start:seq[-1].end]
            return {"local_evidence_excerpt": quote, "local_excerpt_joined": True}
        return None

    def _complete_neighbor(
        self, text: str, chosen: list[_Sentence], candidates: list[_Sentence],
    ) -> dict | None:
        first, last = min(chosen, key=lambda s: s.start), max(chosen, key=lambda s: s.end)
        for item in candidates:
            if item in chosen or item.repeated or any(item.clipped):
                continue
            adding_left = item.end <= first.start
            a, b = (item, first) if adding_left else (last, item)
            if not _adjacent(text, a, b) or b.end - a.start > MAX_PAIRED_PREVIEW:
                continue
            if adjacent_support(text[a.start:a.end], text[b.start:b.end], a.direct & b.direct,
                                self.requested_settings, adding_left=adding_left):
                if span := _span(text, [*chosen, item], paired=False):
                    return span
        return None

    def _context_lead(self, text: str, candidates: list[_Sentence]) -> _Sentence:
        """Prefer a method or setting explained locally to an incidental mention."""
        lead = candidates[0]
        for item in candidates[:12]:
            if item.repeated or any(item.clipped):
                continue
            sentence = text[item.start:item.end]
            for i, part in enumerate(self.questions):
                if not item.scores[i]:
                    continue
                # A separate heading can name a method whose defaults follow.
                if ("default" in part.keywords and item.numbers and re.search(r"\bdefault\b|默认", sentence, re.I)
                        and any(0 <= item.start - h.end <= 60 and h.direct.intersection(part.names)
                                and not h.repeated and not any(h.clipped)
                                and _span(text, [h, item], paired=False) for h in candidates[:12])):
                    return item
                if item.scores[i] < 0.3 * lead.best:
                    continue
                match = item.direct.intersection(part.direct)
                # A named measured range is stronger evidence for that subquestion
                # than a repeated general description of the experiment.
                if (item.numbers and part.conditions.isdisjoint({"rated", "actual"})
                        and named_range(sentence, part.names, self.facets[i][3])):
                    return item
                if len(match) >= 3 and any(
                    measure.search(sentence, named.end(), named.end() + 40)
                    for name in part.names if (named := re.search(
                        r"(?<![a-z0-9-])" + re.escape(name) + r"(?![a-z0-9-])", sentence, re.I))
                    for measure in self.facets[i][3]
                ):
                    return item
                action = re.search(r"\bwe (replace|propose|introduce|remove|derive|subtract)\b", sentence, re.I)
                if len(match) >= 2 and action and action[1].casefold() in part.direct:
                    return item
                if ((part.conditions.intersection(item.direct) and (not part.numeric or not lead.numbers or item.numbers)
                     or action and len(match) >= 2)
                        and any(c.start >= item.end and c.end - item.start <= MAX_PAIRED_PREVIEW
                                and not c.repeated and not any(c.clipped) and self._continuation(text, [item], c)
                                for c in candidates[:12])):
                    return item
        return lead

    def _continuation(self, text: str, chosen: list[_Sentence], other: _Sentence) -> bool:
        """Resolve a nearby pronoun only within the same topic and source interval."""
        for item in chosen:
            first, last = sorted((item, other), key=lambda s: s.start)
            if first.end > last.start or text[first.end:last.start].strip():
                continue
            if not _FOLLOW_UP.search(text[last.start:last.end]):
                continue
            if not first.direct and not last.direct:
                continue
            if any(a and b for a, b in zip(first.scores, last.scores)):
                return True
        return False
