"""Choose a complementary library excerpt without dropping a requested subject or measurement."""
from __future__ import annotations

import re
from collections import Counter

from kb.evidence_excerpt_cues import (
    Cue, Excerpt, _BROAD, _NUMERIC, _counted_terms, bibliography_fragment, fixed_selection,
)
from kb.evidence_fields import field_value, requested_fields
from kb.evidence_methods import is_method_statement
from kb.evidence_questions import QuestionPart, _MEASUREMENT, concepts, excerpt_words
from kb.excerpt_boundaries import ELLIPSIS, SENTENCE_SPLIT, single_page


_PLANNED = re.compile(
    r"\b(?:future work|we (?:plan|intend|hope) to|we will (?:test|evaluate|explore|use|measure|employ))\b"
    r"|未来工作|后续(?:将|计划)|我们(?:将|计划)(?:测试|评估|验证|探索)", re.I,
)


def _plans_only(parts: list[QuestionPart], cues: list[Cue], changes: list[float]) -> bool:
    """A plan can answer a question about plans, not establish a completed evaluation."""
    for part, cue, gain in zip(parts, cues, changes):
        if gain <= 0:
            continue
        if not _PLANNED.search(cue.sentence) or re.search(
            r"\b(?:future|next steps?|plans?|planned|planning|intends?|intended|will|proposed work)\b|未来|打算|计划|后续|将要", part.text, re.I,
        ):
            return False
    return any(gain > 0 for gain in changes)


def _adds_information(parts: list[QuestionPart], option: list[Cue], rows: list[list[Cue]]) -> bool:
    """Compare the proposed repeat with every visible answer, including the outgoing one."""
    for part, cue, peers in zip(parts, option, zip(*rows)):
        if (cue.value or (part.quantity and cue.number and _counted_terms(cue.sentence, cue.terms))
                or (cue.condition and not any(v.condition for v in peers))
                or cue.score > max(v.score for v in peers)
                or cue.terms.difference(*(v.terms for v in peers))):
            return True
    return False


_CONTRAST_PROMPT = re.compile(
    r"\b(?:compare|contrast|differ\w*|versus|vs|unlike|alternative\w*)\b|比较|对比|对照|不同|区别|差异|替代", re.I,
)
_CONTRAST_LEAD = re.compile(
    r"^(?:unlike|different from|in contrast to|as opposed to)\b.{1,150}?,\s*"
    r"(?=we (?:use|propose|introduce|employ|adopt)\b)"
    r"|^(?:与|和).{1,100}?不同[，,]\s*(?=(?:我们|本文|本研究)(?:使用|采用|提出))", re.I,
)


def _contrast_only(quote: str, labels: set[str], parts: list[QuestionPart]) -> bool:
    """An opening contrast names a prior system before describing the authors' own choice."""
    intro = _CONTRAST_LEAD.match(quote)
    if (not intro or SENTENCE_SPLIT.search(intro[0]) or re.search(r"\d", intro[0])
            or any(_CONTRAST_PROMPT.search(p.text) for p in parts)):
        return False
    return (labels <= set(concepts(excerpt_words(intro[0])))
            and labels.isdisjoint(concepts(excerpt_words(quote[intro.end():]))))


def _repeated_count_label(
    item: Excerpt, row: list[Cue], parts: list[QuestionPart], peers: list[tuple[Excerpt, list[Cue]]],
) -> bool:
    """The requested device and every matched term must survive together with its count."""
    if item.whole or item.specific or any(c.value for c in row):
        return False
    for other, values in peers:
        if not item.identifiers <= other.identifiers or not item.terms <= other.terms:
            continue
        if any(part.quantity and cue.value and item.identifiers <= cue.terms
               and _counted_terms(cue.sentence, cue.terms) for part, cue in zip(parts, values)):
            return True
    return False


def _paired_count(
    parts: list[QuestionPart], row: list[Cue], peers: list[Excerpt],
) -> bool:
    """An explicit count for the other named experiment, confirmed by a visible passage in that paper."""
    return any(
        part.quantity and part.names and cue.value and cue.technical_phrase
        and _counted_terms(cue.sentence, cue.terms)
        and any((cue.terms | set(part.names)) <= peer.terms for peer in peers)
        for part, cue in zip(parts, row)
    )


def _recover_phrase(
    parts: list[QuestionPart], hits: list[dict], result: list[tuple[int, dict]],
    candidates: dict[int, Excerpt], cues: dict[int, list[Cue]], counts: Counter,
) -> None:
    """Ignore a single unrelated keyword only when one paper covers all parts more specifically."""
    if (len(result) != 4 or len(parts) < 3 or any(
        _CONTRAST_PROMPT.search(p.text) or re.search(r"\b(?:other|another|separate)\b|另(?:一|外)|其他", p.text, re.I)
        for p in parts
    )):
        return
    first, *rest = [i for i, _ in result]
    if not {first, *rest} <= candidates.keys() or any(fixed_selection(h) for h in hits):
        return
    source = candidates[rest[0]].source
    old = candidates[first]
    if (not source or counts[old.source] != 1 or counts[source] != 4
            or any(candidates[i].source != source for i in rest)
            or old.whole or old.identifiers or old.diagram or old.measured or old.specific or old.pairs
            or _NUMERIC.search(old.quote) or _MEASUREMENT.search(old.quote)
            or re.search(r"\b(?:except|no|not|without|only|unless|never)\b|除外|无|不|未|仅", old.quote, re.I)
            or len(set().union(*(c.terms for c in cues[first]))) > 1):
        return
    alt = next(i for i, item in candidates.items() if item.source == source and i not in rest)
    incoming = candidates[alt]
    names = set().union(*(p.names for p in parts))
    covered = incoming.terms.union(*(candidates[i].terms for i in rest))
    meta = hits[alt - 1].get("meta") or {}
    if (incoming.diagram or incoming.identifiers or not old.terms <= covered
            or meta.get("excerpt_left_clipped") or meta.get("excerpt_right_clipped")
            or not is_method_statement(incoming.quote) or ELLIPSIS in incoming.quote
            or len(names) != 1 or not names <= covered or names & old.terms):
        return
    improved = False
    for new, *previous in zip(cues[alt], *(cues[i] for i in rest)):
        best = max(c.score for c in previous)
        if max(best, new.score) < 4:
            return
        if (new.score > best and len(new.terms) >= 3 and (new.technical_phrase or new.number)
                and new.terms.difference(*(c.terms for c in previous))):
            improved = True
    if improved:
        result[0] = alt, hits[alt - 1]


_CHOICE = re.compile(
    r"\bwe (?:use[ds]?|employ(?:ed)?|chose|choose|adopt(?:ed)?|select(?:ed)?)\b"
    r"|(?:我们|本文|本研究)(?:选择|使用|采用)", re.I,
)


def _choice_in_context(parts: list[QuestionPart], item: Excerpt, others: list[Excerpt]) -> bool:
    """A named subject's follow-up can ask which method was used for a stated purpose."""
    if not _CHOICE.search(item.quote) or ELLIPSIS in item.quote or "\n\n" in item.quote:
        return False
    for part in parts[1:]:
        if not part.context or part.numeric or not re.search(r"^(?:what|which)\b|什么|哪", part.text, re.I):
            continue
        matched = (set(part.terms) & item.terms) - _BROAD
        if len(matched) < 2 or any(matched <= peer.terms for peer in others):
            continue
        sentences = SENTENCE_SPLIT.split(item.quote)
        for before, action in zip(sentences, sentences[1:]):
            verb = _CHOICE.search(action)
            if not verb or not is_method_statement(before) or not is_method_statement(action) or re.search(
                r"\b(?:not|instead of|rather than|without|never|only|except)\b|不|未|而非|除外", action, re.I,
            ):
                continue
            objects = matched.intersection(excerpt_words(re.split(r"[,;，；:：]", action[verb.end():])[0]))
            if objects and (matched - objects).intersection(excerpt_words(before)):
                return True
    return False


def _setting_subject(
    parts: list[QuestionPart], old: Excerpt, incoming: Excerpt, visible: list[Excerpt],
) -> bool:
    """Prefer context for an already identified experiment over an unrelated use of 'size' or 'rate'."""
    if (old.measured or old.specific or old.pairs or old.identifiers or not old.terms
            or not incoming.source or len(visible) < 3
            or any(not part.numeric or not requested_fields(part) or _CONTRAST_PROMPT.search(part.text)
                   for part in parts)
            or re.search(r"\b(?:no|not|never|only|unless|except|without)\b|不|没|无|仅|除外", old.quote, re.I)):
        return False
    fields = frozenset().union(*(requested_fields(p) for p in parts))
    if (not fields.isdisjoint(old.terms) or not old.terms <= set().union(*(v.terms for v in visible))
            or not all(any(field_value(frozenset({f}), v.quote) for v in visible) for f in fields)):
        return False
    # A repeated subject can have one intervening modifier. Require both
    # words together in the prompt and in a visible parameter statement.
    shared = incoming.terms - fields - _BROAD - {"size", "rate"}
    pairs = {(a, b) for part in parts for a, b in zip(part.direct, part.direct[1:])
             if a in shared and b in shared}
    if not pairs or not any(pairs & v.pairs and field_value(fields, v.quote) for v in visible):
        return False
    for sentence in SENTENCE_SPLIT.split(incoming.quote):
        words = concepts(excerpt_words(sentence))
        if any(not pairs.isdisjoint(zip(words, words[step:])) for step in (1, 2)):
            return True
    return False


def _subsumed(i: int, shown: set[int], candidates: dict[int, Excerpt], hits: list[dict]) -> bool:
    """An overlapping chunk can start halfway through a statement already on screen."""
    alt = candidates[i]
    meta = hits[i - 1].get("meta") or {}
    if not single_page(meta) or not alt.source or not alt.quote:
        return False
    for rank in shown:
        other = candidates[rank]
        if other.source == alt.source and alt.quote in other.quote:
            peer = hits[rank - 1].get("meta") or {}
            if single_page(peer) and peer["page_start"] == meta["page_start"]:
                return True
    return False


def _library_follow_up(
    parts: list[QuestionPart], hits: list[dict], result: list[tuple[int, dict]],
    candidates: dict[int, Excerpt], cues: dict[int, list[Cue]], counts: Counter, settings_rows: set[int],
) -> None:
    """Recover at most one detail pushed out by an incidental, single-source mention."""
    shown = {i for i, _ in result}
    if len(result) != 4 or len(candidates) <= 4 or not shown <= candidates.keys():
        return
    owners = set().union(*(p.names for p in parts))
    named = {i: owners.intersection(concepts(excerpt_words(item.quote))) for i, item in candidates.items()}
    seen = Counter(candidates[i].source for i in shown)
    quotes = {candidates[i].quote for i in shown}
    for pos, (index, _) in sorted(enumerate(result), key=lambda pair: -pair[1][0]):
        item = candidates[index]
        if not pos or item.diagram or seen[item.source] != 1 or index in settings_rows:
            continue
        others = shown - {index}
        if item.identifiers and (
            len(seen) < 3 or not any(_CONTRAST_PROMPT.search(p.text) for p in parts)
            or not _repeated_count_label(item, cues[index], parts, [(candidates[k], cues[k]) for k in others])
        ):
            continue
        sole = named[index].difference(*(named[i] for i in others))
        if sole and (item.measured or not _contrast_only(item.quote, sole, parts)):
            continue
        # Keep a unique qualifier (e.g. default) in a comparison. The
        # same protection applies to a source reporting two measurements.
        if (len(seen) == 2 or sum(c.value for c in cues[index]) >= 2) and any(
            cue.value and cue.terms.difference(*(cues[k][j].terms for k in others))
            for j, cue in enumerate(cues[index])
        ):
            continue
        covered = [max(cues[i][j].score for i in others) for j in range(len(parts))]
        if index <= 4 and named[index] and any(
            cue.score >= 5 and cue.score > previous for cue, previous in zip(cues[index], covered)
        ):
            continue
        peak = max(c.score for c in cues[index])
        repeated = any(c.score == peak and v >= peak for c, v in zip(cues[index], covered))
        options = {}
        for i, alt in candidates.items():
            if (i in shown or alt.source not in seen or alt.quote in quotes or alt.diagram
                    or bibliography_fragment(alt.quote) or _subsumed(i, shown, candidates, hits)):
                continue
            if sole and not (repeated and alt.measured and named[i] and seen[alt.source] >= 2
                             and i < index and any(c.score >= 5 and c.number for c in cues[i])):
                continue
            if _plans_only(parts, cues[i], [c.score for c in cues[i]]):
                continue
            # Repeating a paper must not erase the last visible cue for
            # another part or merely repeat information already on screen.
            if any(not old and lone.score and not replacement.score
                   for lone, replacement, old in zip(cues[index], cues[i], covered)):
                continue
            if (i > len(result) and counts[alt.source] < 3 and not alt.measured and not named[i]
                    and not _adds_information(parts, cues[i], [cues[k] for k in shown])):
                continue
            # In an unqualified question a second preview from one paper
            # must add visible evidence before displacing another paper.
            # Mere repetition of the same query phrase is not a new result.
            if alt.source != item.source and not owners and not alt.measured:
                peers = [k for k in others if candidates[k].source == alt.source]
                if not any(
                    cue.value or cue.condition or cue.pairs >= 2 or cue.score > max(cues[k][j].score for k in peers)
                    or cue.terms.difference(*(cues[k][j].terms for k in peers))
                    for j, cue in enumerate(cues[i])
                ) and not (
                    repeated and i < index and not any(fixed_selection(h) for h in hits)
                    and not any(c.condition or c.value for c in cues[index])
                    and _setting_subject(parts, item, alt, [candidates[k] for k in peers])
                ):
                    continue
            # Prefer an earlier, displaced answer. Later alternatives need
            # much stronger source agreement or an especially weak preview.
            strength = max(c.score for c in cues[i])
            if (repeated and i < index and not item.measured and not item.identifiers and alt.source != item.source
                    and not fixed_selection(hits[i - 1]) and not fixed_selection(hits[index - 1])
                    and _choice_in_context(parts, alt, [candidates[k] for k in shown])):
                strength += 4
            if item.identifiers:
                # A third paper can repeat the device code without giving
                # the requested count. Keep both directly compared papers.
                peers = [candidates[k] for k in others if candidates[k].source == alt.source]
                if repeated and strength > peak and _paired_count(parts, cues[i], peers):
                    options[i] = strength, -i
                continue
            if counts[item.source] > 1 and not (i < index and strength >= max(8, peak * 1.5)
                                                 and any(c.value for c in cues[i])):
                continue
            if (counts[alt.source] < 4 and not (i < index and i <= 4) and peak >= 4
                    and not (strength > peak and sum(c.score >= 5 for c in cues[i]) >= 2)):
                continue
            if strength >= 2 and (repeated or strength * 1.7 >= peak):
                options[i] = strength + int(alt.measured) + min(2, len(named[i])), -i
        if options:
            best = max(options, key=options.get)
            result[pos] = best, hits[best - 1]
            return
