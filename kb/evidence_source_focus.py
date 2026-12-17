"""Bounded follow-up inside papers already returned by the active local BM25 index."""
from __future__ import annotations

import copy
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath

from kb.evidence_coverage import _counted_terms, bibliography_fragment, excerpt_cues, ranking_body
from kb.evidence_fields import group_list, requested_fields, requests_groups
from kb.evidence_phase_assignments import comparison_field, section_assignment
from kb.evidence_questions import QuestionPart, _FORMS, _words, concepts, excerpt_words
from kb.evidence_title import TITLE_FIELDS
from kb.excerpt_boundaries import SENTENCE_SPLIT
from kb.product_query_policy import candidate_identity
from kb.retrieval_source_scope import source_path_key
from kb.source_filters import is_temporary_source_path, text_candidate
from kb.tokenize import tokenize

_MAX_PER_SOURCE = 256
_GENRES = frozenset("review tutorial survey handbook manual guideline".split())
_CHANGE = re.compile(r"\b(?:compare|contrast|versus|vs|other|another|different)\b|相比|对比|比较|另一", re.I)
_NAME = re.compile(r"(?<![a-zA-Z0-9])[A-Z][A-Za-z0-9]+")
_CLAIM = re.compile(
    r"\b(?i:called|dubbed|named|we (?:call|name)|we (?:propose|introduce|present)[^.!?\n]{0,70}?, the)"
    r"\s+([A-Z][A-Za-z0-9-]+(?:\s+[A-Z][A-Za-z0-9-]+){0,2})"
)


@dataclass(frozen=True)
class Opening:
    title: frozenset[str]
    introduction: frozenset[str]
    defined: frozenset[str]
    introduced: frozenset[str]
    tokens: tuple[str, ...]


def _opening(path: str, rows: list[dict]) -> Opening:
    """Metadata or the beginning of a paper supplies a hint, never quoted evidence."""
    meta = rows[0]["meta"]
    leading = " ".join(str(row.get("text") or "")[:1800] for row in rows[:3]
                       if str(row["meta"].get("page_start") or "1") in {"1", "2"})[:3400]
    title = " ".join([PurePosixPath(path).stem, *(str(meta.get(k) or "")[:240] for k in TITLE_FIELDS),
                      leading.partition("\n")[0][:160]])
    introduced = frozenset(clause.casefold() for clause in _CLAIM.findall(leading))
    # A paper may expand its own name in prose rather than parentheses.
    # A cited model in the introduction alone is not the named subject.
    title_terms = frozenset(_words(title))
    if "short for" in leading:
        expansion = r"\b([A-Z][A-Za-z0-9-]{2,23}),?\s+short for\s+[A-Z][A-Za-z-]+\s+[A-Z]"
        introduced |= title_terms.intersection(s.casefold() for s in re.findall(expansion, leading))
    defined = set(introduced)
    for match in re.finditer(r"\(([A-Z][A-Za-z0-9-]{1,14})\)", leading):
        code = match[1]
        before = _words(leading[max(0, match.start()-100):match.start()])
        for n in range(2, min(6, len(before)) + 1):
            if code.casefold() == "".join(w[0] for w in before[-n:]) or (
                n == 2 and "".join(c.lower() for c in code if c.isupper()) == before[-2][0] + before[-1][0]
            ):
                defined.update((code.casefold(), " ".join(before[-n:])))
            elif n == 2 and code[0].casefold() == before[-2][0] and code[-1].casefold() == before[-1][0]:
                defined.add(" ".join(before[-n:]))
    tokens = tuple(_words(leading))
    return Opening(title_terms, frozenset(tokens), frozenset(defined), introduced, tokens)


def _compound_hint(name: str, opening: Opening) -> int:
    # Two short prefixes separated by intervening words can readily be
    # accidental. Require an adjacent phrase, with repetition and a title
    # anchor for strong support. An explicit introduction still ranks first.
    stems = re.findall(r"[A-Z][a-z]{2,}", name)
    if len(stems) != 2:
        return 0
    a, b = (s.casefold() for s in stems)
    paired = Counter(x for x, y in zip(opening.tokens, opening.tokens[1:])
                     if x.startswith(a) and y.startswith(b))
    if any(n >= 2 and x in opening.title for x, n in paired.items()):
        return 8
    return 3 if paired else 0


_COMPARISON = re.compile(r"^(?:compare\b|contrast\b|(?:请)?(?:比较|对比))", re.I)
_JOIN = re.compile(r"\s+(?:and|versus|vs\.?|with)\s+|与|和|及", re.I)
_ORDINAL = re.compile(r"\bthe (former|latter)\b|(前者|后者)", re.I)


def _compared_sources(
    parts: list[QuestionPart], heads: dict[str, Opening], beginnings: dict[str, list[str]],
) -> dict[int, str]:
    """Use both sides of an explicit comparison or neither. Never filter by this hint."""
    if (len(heads) < 2 or not parts or not _COMPARISON.match(parts[0].text)
            or not any(_ORDINAL.search(p.text) for p in parts[1:])):
        return {}
    prompt = _COMPARISON.sub("", parts[0].text)
    sides = _JOIN.split(prompt)
    if len(sides) != 2 or re.search(r"[,，、]|(?:\bor\b|或者)", prompt, re.I):
        return {}
    owners = []
    for side in sides:
        words = concepts(_words(side))
        if not words:
            return {}
        pairs = set(zip(words, words[1:]))
        candidates = {}
        for k, first in beginnings.items():
            head = heads[k]
            named = " ".join(words) in head.defined
            phrase = pairs.intersection(zip(first, first[1:]))
            if named or phrase or (len(words) == 1 and words[0] in parts[0].names and words[0] in head.title):
                candidates[k] = (named, len(phrase), len(set(words).intersection(first)))
        if not candidates:
            return {}
        winner = max(candidates, key=candidates.get)
        if winner in owners or list(candidates.values()).count(candidates[winner]) != 1:
            return {}
        owners.append(winner)
    linked = {}
    for j, part in enumerate(parts[1:], 1):
        if part.names or _CHANGE.search(part.text):
            break
        refs = _ORDINAL.findall(part.text.casefold())
        if len(refs) == 1:
            en, zh = refs[0]
            linked[j] = owners[0 if en == "former" or zh == "前者" else 1]
    return linked


def _source_scores(parts: list[QuestionPart], heads: dict[str, Opening]) -> list[dict[str, float]]:
    display = {m[0].casefold(): m[0] for part in parts for m in _NAME.finditer(part.text)}
    out = []
    beginnings = {key: concepts(head.tokens[:28]) for key, head in heads.items()}
    pairs = {key: set(zip(words, words[1:])) for key, words in beginnings.items()}
    for part in parts:
        labels = [w for name in (part.names or part.context) for w in _words(name) if len(w) >= 3]
        phrase = set(zip(part.direct, part.direct[1:]))
        # A shared first word of a multiword subject is not a title match.
        # Compare separate names independently when a conjunction intervenes.
        subject = part.names or part.context
        joined = len(subject) > 1 and (part.context or " ".join(subject) in part.text.casefold())
        weights = {}
        genre = part.keywords & _GENRES
        for path, head in heads.items():
            weight = 0
            complete = not joined or all(
                name in head.title or name in head.introduction or name in head.defined for name in labels
            )
            for name in dict.fromkeys(labels) if complete else ():
                if name in head.introduced or (name in head.defined and name in head.title):
                    weight += 10
                elif name in head.defined:
                    weight += 6
                else:
                    literal = 3 if name in head.title else int(name in head.introduction)
                    weight += max(literal, _compound_hint(display.get(name, ""), head))
            # Longer matches outrank an isolated subject in a related-work discussion.
            if len(labels) > 1 and " ".join(labels) in head.defined:
                weight += 4 if head.introduced and " ".join(labels) not in head.introduced else 10
            overlap = phrase & pairs[path]
            weight += 2 * min(2, len(overlap))
            if genre & head.title:
                weight += 6
            elif genre and overlap:
                weight = min(1, weight)
            weights[path] = weight
        # Break a tie on an unnamed topic only when one opening matches
        # a distinctive phrase and the other matches are all repetitions.
        if not labels and not genre and max(weights.values(), default=0) == 2:
            tied = [key for key, value in weights.items() if value == 2]
            if len(tied) > 2:
                matches = Counter(pair for key in tied for pair in phrase & pairs[key])
                unique = [key for key in tied if any(matches[pair] == 1 for pair in phrase & pairs[key])]
                if len(unique) == 1:
                    weights[unique[0]] += 1
        out.append(weights)
    for j, source in _compared_sources(parts, heads, beginnings).items():
        if max(out[j].values()) < 6:
            out[j][source] = 6
    # A leading clause such as "in the ... paper, ..." supplies a soft
    # source prior for the following ellipsis. A comparison or a different
    # subject ends it. Never infer this from an incidental term in the body.
    if (parts and out[0] and not _COMPARISON.match(parts[0].text)
            and re.search(r"\b(?:paper|article|study)\b|论文|文中", parts[0].text, re.I)
            and (peak := max(out[0].values())) >= 2 and list(out[0].values()).count(peak) == 1):
        source = max(out[0], key=out[0].get)
        for part, hints in zip(parts[1:], out[1:]):
            if (part.names or any(hints.values())
                    or re.search(r"\b(?:other|different|contrast|compare)\b|另一|对比|比较", part.text, re.I)):
                break
            hints[source] = min(6, peak + 2)
    return out


_REFERENT = re.compile(
    r"\b(?:this|that|same)\s+[a-z-]+(?:\s+[a-z-]+)?\b|(?:该|上述|这项|同一)[\u4e00-\u9fff]{2,10}", re.I,
)
_GENERIC_REFERENCE = frozenset("paper method study experiment data system model rate value 论文 方法 研究 实验 数据 系统 模型".split())


def linked_measurements(parts: list[QuestionPart], hits: list[dict], order: list[int]) -> dict[int, str]:
    """Identify explicit follow-ups only within the active retrieval scope."""
    linked = {}
    for j, part in enumerate(parts[1:], 1):
        previous = parts[j - 1]
        if (part.names or len(previous.names) > 1 or not part.asks_for_value or not requested_fields(part)
                or re.search(r"\b(?:another|other|different|contrast|compare|versus|vs)\b|另一|对比|比较",
                             previous.text + " " + part.text, re.I)):
            continue
        shared = set(previous.direct).intersection(part.direct) - _GENERIC_REFERENCE
        if not shared or not any(shared.intersection(concepts(_words(ref))) for ref in _REFERENT.findall(part.text)):
            continue
        # A topic word alone cannot identify an experiment. Require several
        # cues together, including a phrase, in exactly one of the papers.
        sources = set()
        for index in order:
            hit = hits[index]
            if not text_candidate(hit.get("meta") or {}):
                continue
            body = ranking_body(hit, previous.text)
            if not body or bibliography_fragment(body):
                continue
            cue = excerpt_cues([previous], body)[0]
            if cue.technical_phrase and len(cue.terms) >= 3 and cue.score >= 6:
                sources.add(candidate_identity(hit)[0])
        if len(sources) == 1:
            linked[j] = next(iter(sources))
    return linked


def _local_terms(part: QuestionPart) -> set[str]:
    terms = set(part.keywords) | set(part.terms)
    for group in _FORMS:
        if group[0] in part.keywords:
            terms.update(group)
    terms.update(w + "s" for w in list(terms) if len(w) >= 4 and w.isascii() and w.isalpha())
    return {word for word in tokenize(" ".join(sorted(terms))) if not word.isdecimal()}


def _observed_count(part: QuestionPart, row: dict) -> bool:
    """Require a requested noun next to the count in the same sentence."""
    body = ranking_body(row, part.text)
    if not body or bibliography_fragment(body):
        return False
    cue = excerpt_cues([part], body)[0]
    return cue.value and _counted_terms(cue.sentence, cue.terms)


def _missing(part: QuestionPart, previews: list[set[str]]) -> bool:
    wanted = set(part.direct) - set(part.names)
    # A results paragraph can name a subset of the datasets. Reserve a
    # lookup for the inventory even when that paragraph matches every word.
    if len(wanted) < 2 or part.conditions or part.numeric or requests_groups(part):
        return True
    return not any(len(wanted & group) >= max(2, 0.75 * len(wanted)) for group in previews)


class PaperPostings:
    """Per-index, read-only row positions. No query, glossary or cross-library cache."""

    def __init__(self, rows: list[dict]):
        grouped: dict[str, list[int]] = {}
        for i, row in enumerate(rows):
            meta = row.get("meta") or {}
            key = source_path_key(meta.get("source_path"))
            if not key or not text_candidate(meta):
                continue
            grouped.setdefault(key, []).append(i)
        self.rows = {k: tuple(indices) for k, indices in grouped.items() if not is_temporary_source_path(k)}
        self.openings = {k: _opening(k, [rows[i] for i in indices[:3]]) for k, indices in self.rows.items()}
        self.by_definition: dict[str, list[str]] = {}
        self.by_name: dict[str, list[str]] = {}
        for key, head in self.openings.items():
            for token in head.defined | (head.title & _GENRES):
                self.by_definition.setdefault(token, []).append(key)
            for token in head.defined | head.title | {t[:3] for t in head.introduction if len(t) > 3}:
                self.by_name.setdefault(token, []).append(key)
            # One posting per paper. Repetitions in an abstract must not
            # consume several of the bounded source lookup positions.
            for code in {x[:3] + "-" + y[:3] for x, y in zip(head.tokens, head.tokens[1:])
                         if len(x) >= 3 and len(y) >= 3 and x in head.title}:
                self.by_name.setdefault(code, []).append(key)

    def _include_phrases(
        self, parts: list[QuestionPart], tail: list[str], heads: dict[str, Opening],
    ) -> None:
        """Use spare opening slots for unrepresented phrases in first-pass papers."""
        if not tail or len(heads) >= 36:
            return
        pairs = {(a, b) for part in parts for a, b in zip(part.direct, part.direct[1:])
                 if min(len(a), len(b)) >= 4 and a.isalpha() and b.isalpha()}
        # A common pair already represented (e.g. "learning rate") should
        # not fill the remaining slots with similar papers.
        for head in heads.values():
            if not pairs:
                return
            words = concepts(head.tokens[:28])
            pairs.difference_update(zip(words, words[1:]))
        for key in tail:
            if not pairs or len(heads) >= 36:
                break
            if key in heads or key not in self.openings:
                continue
            head = self.openings[key]
            words = concepts(head.tokens[:28])
            if not pairs.isdisjoint(zip(words, words[1:])):
                heads[key] = head

    def _follow_subject(
        self, parts: list[QuestionPart], weights: list[dict[str, float]], frequencies: list[dict],
    ) -> None:
        """Use a distinctive opening only while the follow-ups fit the same work."""
        lead = weights[0]
        peak = max(lead.values())
        if peak < 6 or list(lead.values()).count(peak) != 1:
            return
        if _CHANGE.search(parts[0].text):
            return
        key = max(lead, key=lead.get)
        for part, hints in zip(parts[1:], weights[1:]):
            if _CHANGE.search(part.text):
                break
            # A new method, dataset or experiment must actually appear in
            # this paper. An unsupported name ends the soft preference.
            if not part.names and max(hints.values()) > max(1, hints[key]):
                break
            if part.context and any(v >= 2 for k, v in hints.items() if k != key):
                terms = _local_terms(part) - set(part.context)
                if terms and not any(terms.intersection(frequencies[i]) for i in self.rows[key][:_MAX_PER_SOURCE]):
                    # A subject copied across a question mark is weaker
                    # than a new topic that the previous article lacks.
                    hints[key] = 0
                    break
            if part.names:
                names = tokenize(" ".join(part.names))
                if (max(hints.values()) > 6 and hints[key] < max(hints.values())) or not all(
                    any(t in frequencies[i] for i in self.rows[key][:_MAX_PER_SOURCE]) for t in names
                ):
                    break
            hints[key] = max(hints[key], min(8, peak))
            # An explicit opening scope can break a tie between several
            # expansions of a subsequent proper name, never an independent
            # paper request or a stronger definition in another work.
            if (part.names and hints[key] == max(hints.values()) == 6
                    and list(hints.values()).count(6) > 1
                    and re.match(r"^(?:in\b|within\b|在|根据)", parts[0].text, re.I)
                    and not re.search(r"\b(?:in|according to|paper|study)\b|在|根据|论文", part.text, re.I)):
                hints[key] += 1

    def expand(
        self, parts: list[QuestionPart], hits: list[dict], order: list[int], top_k: int, *,
        chunks: list[dict], frequencies: list[dict], idf: dict[str, float],
    ) -> tuple[list[dict], list[dict[str, float]]]:
        # A subquestion may first hit a paper well past the first 24 raw
        # sources. Include the diversified leaders within the same cap.
        sources = [candidate_identity(hits[i])[0] for i in order[:top_k]]
        paths = list(dict.fromkeys([*sources, *(candidate_identity(h)[0] for h in hits[:160])]))
        heads = {k: self.openings[k] for k in paths[:24] if k in self.openings}
        # A widely cited name can fill the local pool with other papers.
        # Reserve lookup space for its definition, independently of mentions.
        for part in parts:
            for name in [*part.names[:4], " ".join(part.names), *sorted(part.keywords & _GENRES)]:
                matches = self.by_definition.get(name, [])
                if len(matches) <= 6:
                    heads.update((k, self.openings[k]) for k in matches if len(heads) < 36)
        for part in parts:
            for name in _NAME.findall(part.text):
                stems = re.findall(r"[A-Z][a-z]{2,}", name)
                if len(stems) == 2:
                    code = "-".join(w[:3].casefold() for w in stems)
                    for k in self.by_name.get(code, [])[:6]:
                        if len(heads) < 36:
                            heads.setdefault(k, self.openings[k])
            for name in part.names[:4]:
                for token in (name, name[:3]):
                    matches = self.by_name.get(token, [])
                    if len(matches) <= 6:
                        heads.update((k, self.openings[k]) for k in matches if len(heads) < 36)
        self._include_phrases(parts, paths[24:], heads)
        weights = _source_scores(parts, heads)
        if len(heads) > 1:
            self._follow_subject(parts, weights, frequencies)
            for j, source in linked_measurements(parts, hits, order[:top_k * 2]).items():
                hints = weights[j]
                if source in hints and (peak := max(hints.values())) < 6:
                    hints[source] = min(6, peak + 2)
        if not heads or len(hits) >= 160:
            return [], weights
        previews = [set(concepts(excerpt_words(str(hits[i].get("text") or "")[:1400]))) for i in order[:top_k]]
        seen = {candidate_identity(h) for h in hits}
        counts = Counter(sources)
        first = {key: sources.index(key) for key in counts}
        # Break a tie on a repeated abbreviation only if the same paper
        # fits two different subjects and also leads the first-pass results.
        if len(counts) > 1:
            lead, count = counts.most_common(1)[0]
            if (count > top_k // 2 and lead in heads
                    and len({p.names for p, w in zip(parts, weights) if p.names and w[lead] >= 6}) >= 2):
                for hints in weights:
                    if hints[lead] == max(hints.values()) == 6:
                        hints[lead] += 1
        batches = []
        budget = min(160 - len(hits), 3 * top_k, 36)
        for part, hints in zip(parts, weights):
            # A background paper can repeat nearly all the topic words.
            # For a single strong title/definition match, check coverage
            # inside that source before skipping the bounded follow-up.
            check = previews
            if len(heads) > 1 and (peak := max(hints.values())) >= 6 and list(hints.values()).count(peak) == 1:
                check = [words for source, words in zip(sources, previews) if hints.get(source) == peak]
            if not _missing(part, check):
                # Repetition in a method and results section can hide the
                # actual definition. Only spend a slot on that ambiguity
                # when doing so cannot crowd out a different subject.
                subject = max(hints, key=hints.get)
                if check is previews or not all(w.get(subject, 0) >= 6 for w in weights):
                    continue
            terms = sorted(w for w in _local_terms(part) if w in idf and w not in part.names)
            if not terms:
                continue
            # Limit work even for very long books. Use the corpus IDF and
            # document frequencies already held by this retriever.
            relevant = [k for k in heads if k in counts or k in paths or hints[k] >= 6]
            # Keep first-pass rank as the tie break when each paper has
            # one representative. Corpus order must not decide which
            # experiment gets all the follow-up slots.
            papers = sorted(relevant, key=lambda k: (-hints[k], -counts[k], first.get(k, top_k)))[:3]
            # Several weak opening hints should not use up every follow-up
            # slot before we inspect the source that actually names the
            # compound subject twice in the first-pass passages.
            name = " ".join(part.names or part.context)
            if (sources and len(name.split()) >= 2 and sources[0] in relevant and sources[0] not in papers[:1]
                    and not _CHANGE.search(part.text)
                    and max(hints.values(), default=0) < 6 and counts[sources[0]] * 2 >= len(sources)):
                pattern = re.compile(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])", re.I)
                matches = {(key, body) for key, i in zip(sources, order)
                           if pattern.search(body := str(hits[i].get("text") or "")[:6000])}
                if len(matches) >= 2 and all(key == sources[0] for key, _ in matches):
                    papers = [sources[0], *(k for k in papers if k != sources[0])][:3]
            width = min(12, top_k + 2 * int(bool(part.conditions or part.numeric)))
            field = comparison_field(part)
            inventory = requests_groups(part)
            by_paper = []
            for path in papers:
                indices = self.rows[path]
                step = max(1, (len(indices) + _MAX_PER_SOURCE - 1) // _MAX_PER_SOURCE)
                positives = []
                for i in indices[::step]:
                    freq = frequencies[i]
                    if candidate_identity(chunks[i]) in seen:
                        continue
                    value = sum(max(0.0, idf[t]) * min(2, freq[t]) for t in terms if t in freq)
                    if value > 0:
                        if {"class", "score"} <= part.keywords and any(t in freq for t in ("logit", "logits", "softmax")):
                            value *= 2
                        if field and section_assignment(str(chunks[i].get("text") or "")[:6000], field):
                            value *= 2
                        if inventory and ("dataset" in freq or "datasets" in freq):
                            if any(group_list(s) for s in SENTENCE_SPLIT.split(str(chunks[i].get("text") or "")[:6000])):
                                value *= 2
                        positives.append((-value, i))
                shortlist = [i for _, i in sorted(positives)[:width]]
                # Round-robin can leave only two slots per paper. Protect
                # observed counts from repeated background terms without
                # changing which papers participate or expanding the search.
                if (part.quantity and not any(hints.values()) and len(papers) > 1
                        and counts[path] * 2 > len(sources) and re.search(r"\bhow many\b|多少个|几个", part.text, re.I)):
                    shortlist.sort(key=lambda i: not _observed_count(part, chunks[i]))
                by_paper.append(shortlist)
            if not any(hints.values()) and len(papers) > 1:
                # No title or subject resolves this part. Try alternatives
                # before exhausting a paper's second-tier candidates.
                batches.append([group[n] for n in range(width) for group in by_paper if n < len(group)])
            else:
                batches.append([i for group in by_paper for i in group])
        extra = []
        # Interleave subquestions before adding the second candidate for any one of them.
        for n in range(max(map(len, batches), default=0)):
            for batch in batches:
                if n >= len(batch):
                    continue
                i = batch[n]
                row = chunks[i]
                key = candidate_identity(row)
                if key in seen:
                    continue
                seen.add(key)
                extra.append({"id": row.get("id", str(i)), "text": row.get("text", ""),
                              "meta": copy.deepcopy(row.get("meta") or {})})
                if len(extra) >= budget:
                    return extra, weights
        return extra, weights
