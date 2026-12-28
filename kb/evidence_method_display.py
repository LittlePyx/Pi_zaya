"""Use a spare display position for stronger evidence in the same paper."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from kb.chinese_answer_slots import AnswerSlot, answer_slots
from kb.chinese_method_evidence import MethodTarget, _EXCLUDE, method_targets
from kb.evidence_excerpt_cues import fixed_selection
from kb.evidence_coverage import (
    Excerpt, _BROAD, _CAPTION, _NUMERIC, _label_block, bibliography_fragment, covered_aspects, excerpt_cues,
)
from kb.evidence_method_balance import distinctive_terms, study_voice
from kb.evidence_method_statements import declared_roles, requested_role, sample_count
from kb.evidence_methods import (
    MethodHints, is_method_statement, matches_method_subject, method_answers, method_requests,
)
from kb.evidence_questions import QuestionPart, _EXPERIMENT_ID, _MEASUREMENT, question_parts, settings
from kb.excerpt_boundaries import BLOCK_BOUNDARY, ELLIPSIS, MAX_PREVIEW, SENTENCE_SPLIT, numbered_labels, single_page
from kb.question_display_coverage import reserve_question_displays
from kb.retrieval_source_scope import source_path_key


@dataclass(frozen=True)
class _Support:
    strength: list[float]
    literal: list[float]
    aspects: set[tuple[int, str]]
    reported: bool
    protected: bool
    topics: set[tuple[int, str]]


_USE_REQUEST = re.compile(
    r"\b(?:use[ds]?|employ(?:ed)?|cho(?:se|ose)|adopt(?:ed)?|select(?:ed)?|experiment(?:ed)? with)\b"
    r"|采用|使用|选择", re.I,
)
_USE = re.compile(
    r"\bwe (?:also |further )?(?:(?:focus|concentrate) on|use[ds]?|employ(?:ed)?|apply|applied|"
    r"adopt(?:ed)?|chose|choose|experiment(?:ed)? with)\s|(?:我们|本研究|本文)(?:采用|使用|选择)", re.I,
)
_CLAUSE = re.compile(
    r"[,;，；]|\b(?:but|while|whereas|though|because|except|instead of|rather than|versus|against|"
    r"compared (?:with|to))\b|但是|而非|而不是", re.I,
)
_BACKGROUND = re.compile(
    r"\b(?:(?:unrelated|earlier|past|prior|previous|other) (?:work|studies|research)|et al\.)|"
    r"(?:以往|其他|已有|过去)(?:工作|研究)", re.I,
)
_NEGATIVE = re.compile(r"\b(?:no|not|without|none|never|unless|except|neither)\b|没有|不|未|并非|除非|仅限", re.I)
_SETTING = re.compile(
    r"(?:(?P<field>\b(?:dimension(?:ality)?|size|width|threshold))\s*(?:of|is|was|:|=)|"
    r"(?P<zh>维度|大小|宽度|阈值)(?:是|为|=))\s*(?:(?:fixed|set) (?:to|at) |"
    r"(?:equal to|given by) [^\d;:.,。]{1,64},\s*(?:which is|i\.e\.) )?\d+(?![\w%])", re.I,
)


def _declaration(part: QuestionPart, terms: set[str], quote: str) -> float:
    """Match the object of the authors' choice or a specific setting within the same clause."""
    if not terms or not is_method_statement(quote) or _BACKGROUND.search(quote):
        return 0
    if part.numeric:
        for match in _SETTING.finditer(quote):
            field = (match["field"] or match["zh"]).lower()
            if field not in part.keywords:
                continue
            prefix = _CLAUSE.split(quote[:match.start()])[-1]
            if ((terms - {field}) & distinctive_terms(prefix[-48:])
                    and not _NEGATIVE.search(prefix) and matches_method_subject(part, prefix + match[0])):
                return 4
    elif _USE_REQUEST.search(part.text):
        for clause in _CLAUSE.split(quote):
            action = _USE.search(clause)
            if not action or _NEGATIVE.search(clause) or not matches_method_subject(part, clause):
                continue
            shared = terms & distinctive_terms(clause[action.end():action.end()+64])
            if any(not t.isascii() or (len(t) >= 3 and t.isalpha()) for t in shared - _BROAD):
                return 2.5
    return 0


def _qualification(part: QuestionPart, common: set[str], context: str) -> bool:
    """Adjacent context may protect a slot. It never supplies a new match."""
    if not common or not context:
        return False
    return any((_NEGATIVE.search(s) or part.numeric and _NUMERIC.search(s)) and common & distinctive_terms(s)
               for s in SENTENCE_SPLIT.split(context))


def _support(
    parts: list[QuestionPart], requests: list[tuple[bool, ...]], quote: str, keywords: list[set[str]],
    context: str = "",
) -> _Support:
    cues = excerpt_cues(parts, quote)
    aspects = covered_aspects(cues, requests)
    words = distinctive_terms(quote)
    hints = MethodHints.read(quote)
    action, report = study_voice(quote, hints)
    roles = declared_roles(quote)
    protected = sample_count(quote)
    reported = False
    strength, topics = [], set()
    for j, (part, cue, answer) in enumerate(zip(parts, cues, method_answers(parts, requests, quote))):
        common = words & keywords[j]
        if _qualification(part, common, context) or (common and _NEGATIVE.search(quote)):
            protected = True
        if requested_role(part) in roles:
            answer = 4
        elif not answer:
            answer = _declaration(part, common, quote)
        if answer:
            aspects.add((j, "statement"))
        # "Topic present" alone cannot distinguish two requested conditions.
        aspects.update((j, "term/" + word) for word in cue.terms)
        if cue.pairs:
            aspects.add((j, "phrase"))
        if cue.technical_phrase:
            aspects.add((j, "technical"))
        if cue.value or (cue.terms and cue.number and part.numeric):
            protected = True
        topics.update((j, term) for term in common)
        matches = matches_method_subject(part, quote)
        if matches and (part.names or part.context) and cue.terms:
            aspects.add((j, "subject"))
        if answer or (matches and common and hints.owned and is_method_statement(quote)):
            reported = True
        voice = action + report if matches and (cue.score or answer) else 0
        strength.append(max(0.0, cue.score + answer + voice + 0.5 * len(common)))
    return _Support(strength, [cue.score for cue in cues], aspects, reported, protected, topics)


def _replacement(items: list[_Support], *, partial: bool) -> tuple[int, int] | None:
    """Protect the lead, the best visible match for every part and all previous roles."""
    columns = list(zip(*(row.strength for row in items)))
    scaled = [[value / max(1.0, max(col)) for value in col] for col in columns]
    prior = [max(col[:4]) for col in scaled]
    # A first-person report can win on salience alone. Preserve the strongest
    # literal clue for every question independently of that reporting bonus.
    literal = list(zip(*(row.literal for row in items)))
    peaks = [max(col[:4]) for col in literal]
    before = set.union(*(row.aspects for row in items[:4]))

    def relevance(i: int) -> float:
        values = [col[i] for col in scaled]
        return 0.5 * (max(values) + sum(values) / len(values))

    # Give close calls to the incumbent. A new leader for one question
    # is worth more than another mention of an already covered topic.
    best, choice = 0.25, None
    for new in range(4, len(items)):
        if not items[new].reported:
            continue
        adds = items[new].aspects - before
        if not (any(col[new] > score for col, score in zip(scaled, prior)) or
                any(kind in {"statement", "method", "specific", "condition", "subject", "phrase", "technical"}
                    for _, kind in adds)):
            continue
        for old in (3, 2):
            if items[old].protected:
                continue
            # When some slots cannot be scored we cannot assume the same
            # subject is covered elsewhere. Require the incoming sentence
            # itself to preserve those terms on the same subquestion.
            if partial and not items[old].topics <= items[new].topics:
                continue
            group = [i for i in range(4) if i != old] + [new]
            if not before <= set.union(*(items[i].aspects for i in group)):
                continue
            if any(max(col[i] for i in group) < score for col, score in zip(literal, peaks)):
                continue
            after = [max(col[i] for i in group) for col in scaled]
            if any(a < b for a, b in zip(after, prior)):
                continue
            gain = sum(after) - sum(prior) + relevance(new) - relevance(old)
            if gain > best:
                best, choice = gain, (old, new)
    return choice


def prefer_visible_statement(
    prompt: str, hits: list[dict], result: list[tuple[int, dict]], candidates: dict[int, Excerpt],
    preview: Callable[[dict], str], *, rendered: list[dict] | None = None,
) -> None:
    """Only reconsider an untouched first four. Never change the hit set or citation numbers."""
    if (not 4 < len(hits) <= 6 or [i for i, _ in result] != [1, 2, 3, 4]
            or rendered is not None and len(rendered) != len(hits)
            or len({source_path_key((h.get("meta") or {}).get("source_path")) for h in hits}) != 1
            or _EXPERIMENT_ID.search(prompt) or numbered_labels(prompt)):
        return
    requests = method_requests(prompt)
    if not requests:
        return
    parts = question_parts(prompt)
    # A single cut quotation stays fixed. If cuts affect both the visible
    # set and its alternatives we lack a complete side for comparing roles.
    clipped = [bool(h["meta"].get("excerpt_left_clipped") or h["meta"].get("excerpt_right_clipped"))
               for h in hits]
    if any(clipped[:4]) and any(clipped[4:]):
        return
    keywords = [distinctive_terms(part.text) for part in parts]
    blank = _Support([0.0] * len(parts), [0.0] * len(parts), set(), False, True, set())
    items, indices, seen = [], [], set()
    for i, hit in enumerate(hits, 1):
        meta, item = hit["meta"], candidates.get(i)
        if (meta.get("local_excerpt_joined") or meta.get("local_companion_of") or meta.get("local_phrase_match")
                or meta.get("structured_kind") or meta.get("local_table_row") or meta.get("citation_plan_evidence_quote")
                or meta.get("evidence_ready") is False
                or (meta.get("page_start") or meta.get("page_end")) and not single_page(meta)):
            return
        if item and (item.diagram or item.identifiers or BLOCK_BOUNDARY.search(item.quote)
                     or _CAPTION.search(item.quote) or _label_block(item.quote) or bibliography_fragment(item.quote)):
            return
        sentence = preview(hit)
        if (not item or not sentence or sentence in seen or sentence not in item.quote
                or clipped[i-1]
                or len([s for s in SENTENCE_SPLIT.split(sentence) if s.strip()]) != 1):
            if i <= 4:
                items.append(blank)
                indices.append(i)
        else:
            context = ""
            if i in (3, 4) and rendered and rendered[i-1] is not hit:
                raw = rendered[i-1]["meta"]["local_evidence_excerpt"]
                context = raw.replace(meta["local_evidence_excerpt"], "\n\n")
            items.append(_support(parts, requests, sentence, keywords, context))
            indices.append(i)
        seen.add(sentence)
    partial = len(items) < len(hits) or any(item is blank for item in items)
    if len(items) > 4 and (change := _replacement(items, partial=partial)):
        old, new = change
        index = indices[new]
        result[old] = index, hits[index - 1]


_WEIGHT_RATIO = re.compile(
    r"\b(?:are|were|is|was) weighted (?:by )?\d+(?:\.\d+)? times (?:more|less|higher|lower) than\b", re.I,
)


def _weighted_contrast(target: MethodTarget, sentence: str) -> bool:
    """Rank an explicit weight comparison only in the existing visible candidates."""
    part = target.part
    if ("权重" not in part.text or target.names or target.conditions - {"training"}
            or len(sentence) > MAX_PREVIEW or _EXCLUDE.search(sentence)
            or not sentence.endswith(".") or BLOCK_BOUNDARY.search(sentence) or _CAPTION.search(sentence)
            or not _WEIGHT_RATIO.search(sentence) or settings(sentence) - {"training"}
            or re.search(r"\b(?:if|may|previous|prior|cannot|et al|inference|testing|evaluation)\b", sentence, re.I)):
        return False
    cue = excerpt_cues([part], sentence)[0]
    return len(cue.terms - {"weight", "train"}) >= 3


def prefer_visible_method(
    query: str, hits: list[dict], selected: list[tuple[int, dict]], preview: Callable[[dict], str],
) -> list[tuple[int, dict]]:
    """Trade one redundant citation for a complete answer already in the six."""
    if (len(selected) != 4 or not 4 < len(hits) <= 6 or numbered_labels(query)
            or _EXPERIMENT_ID.search(query) or any(fixed_selection(hit) for hit in hits)):
        return selected
    sources = {source_path_key((h.get("meta") or {}).get("source_path")) for h in hits}
    if len(sources) != 1 or not all(sources):
        return selected
    selected = _prefer_method(query, hits, selected, preview)
    return reserve_question_displays(query, hits, selected, preview)


def _prefer_method(
    query: str, hits: list[dict], selected: list[tuple[int, dict]], preview: Callable[[dict], str],
) -> list[tuple[int, dict]]:
    targets = (*method_targets(query), *answer_slots(query))
    if not targets:
        return selected
    parts = question_parts(query)
    quotes = {i: preview(h) for i, h in enumerate(hits, 1)}
    rows = {i: excerpt_cues(parts, s) for i, s in quotes.items()}
    shown = {i for i, _ in selected}
    swaps = []
    for target in targets:
        j = parts.index(target.part)
        strengths = {}
        for i, quote in quotes.items():
            meta = hits[i - 1]["meta"]
            if (not single_page(meta) or meta.get("excerpt_left_clipped") or meta.get("excerpt_right_clipped")
                    or not quote or bibliography_fragment(quote)):
                continue
            # Score a single unedited sentence. Context either side of an
            # omission cannot supply a subject missing from that sentence.
            text = " ".join(str(hits[i - 1].get("text") or "").split())
            for sentence in SENTENCE_SPLIT.split(quote.replace(ELLIPSIS, "\n\n")):
                s = sentence.strip()
                # The display strips a final full stop. Restore it for scoring
                # only if the exact punctuated sentence occurs in this source.
                if s and not s.endswith(".") and s + "." in text:
                    s += "."
                if not s or s not in text:
                    continue
                strength = target.score(s)
                if not strength and isinstance(target, MethodTarget) and _weighted_contrast(target, s):
                    # Explicit subject/action statements always win a tie in topic coverage.
                    strength = 3.0
                if strength:
                    strengths[i] = max(strengths.get(i, 0.0), strength)
        peak = max((strengths.get(i, 0) for i in shown), default=0)
        for i, value in strengths.items():
            if i in shown or value <= peak:
                continue
            for pos, (old, _) in enumerate(selected[1:], 1):
                if any(c.value for c in rows[old]) or _SETTING.search(quotes[old]):
                    continue
                others = (shown - {old}) | {i}
                # A weak contextual fragment and the named comparison belong
                # to one question. Never trade another question's own subject.
                shared = set()
                if (isinstance(target, AnswerSlot) and target.names and target.text.count("，") == 1
                        and re.search(r"相比|相较|对比|差别|差异", target.text)
                        and not _MEASUREMENT.search(quotes[old])):
                    prefix = target.text.partition("，")[0].strip()
                    shared = {col for col, p in enumerate(parts)
                              if p.text == prefix and not p.names and not p.numeric and not p.conditions
                              and rows[old][col].score <= 2 and rows[old][col].terms & rows[i][col].terms}
                if any(c.score >= 2 and col not in shared and not any(rows[k][col].score >= c.score for k in others)
                       for col, c in enumerate(rows[old]) if col != j):
                    continue
                swaps.append((value - peak, -max(c.score for c in rows[old]), -i, pos))
    if not swaps:
        return selected
    _, _, neg, pos = max(swaps)
    result = selected.copy()
    result[pos] = (-neg, hits[-neg - 1])
    return result
