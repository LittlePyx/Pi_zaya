"""Bounded reranking of experiment details. Never widen a source selection here."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from kb.chinese_answer_slots import reserve_answer
from kb.chinese_method_evidence import prioritize_method_claim
from kb.evidence_coverage import bibliography_fragment, ranking_body
from kb.evidence_incidental_matches import prefer_report
from kb.evidence_page_spans import PageSpan, rank_page_spans
from kb.evidence_fields import (
    complete_settings, detail_bonus, field_value, parameter_support, requested_fields, without_references,
)
from kb.evidence_library_topics import prefer_introduced_subject, prefer_named_settings, prefer_subject_matches
from kb.evidence_method_balance import balance_methods
from kb.evidence_methods import method_requests
from kb.evidence_phase_assignments import lead_with_phases, phase_columns
from kb.evidence_questions import QuestionPart, _MEASURE_TYPES, _words, concepts, local_concepts, question_parts, settings
from kb.evidence_rank_slots import paired_measurement_subjects
from kb.evidence_source_focus import linked_measurements
from kb.excerpt_boundaries import BLOCK_BOUNDARY, EXPLICIT_IDENTIFIER, SENTENCE_SPLIT
from kb.product_query_policy import candidate_identity, merge_expanded_results
from kb.retriever import BM25Retriever

_GENERIC = frozenset("at as when who in why their more other paper article example actual compare model experiment "
                     "use different method data example material result additional describe across study evaluation "
                     "which specific same way how make".split())
_SETTING = frozenset("warmup decay weight momentum optimizer step epoch size learning dimension patch batch "
                     "kernel width frequency wavelength pretraining finetuning rate interval".split())
_VALUE = re.compile(r"(?<![\w.-])\d+(?:[.,]\d+)*(?:\s*(?:[%×°±]|[kMG]\b))?(?![A-Za-z])")
_ASSIGN = re.compile(r"(?:[=:]|(?:\bis|\bwas|\bof|set to|trained for|used?|with|at|by|for)\s+|为)\s*[-+−]?\d", re.I)
_FIGURE = re.compile(r"\[\d[\d,\s–-]*\]|\b(?:figure|fig|table|eq|section|sec)\.?\s*\d+(?:\.\d+)*|\b(?:19|20)\d{2}\b", re.I)
_ACTION = re.compile(
    r"\b(?:we (?:use|train|introduce|set|employ|apply|follow|replace|choose|obtain)|"
    r"our (?:approach|experiment|model)|used|obtained|measured|chosen|achieve[sd]?|proposed)\b", re.I,
)
_BOUND_TERMS = frozenset({"bound", "limit", "上限", "下限", "上界", "下界"})
_BOUND_VALUE = re.compile(
    r"(?:\b(bound|limit)\s+(?:is|was|of)\s+|(上限|下限|上界|下界)\s*(?:为|是|=)\s*)[-+−]?\d", re.I,
)
_ACTION_ZH = re.compile(r"我们|采用|测得|使用|选择")
_ASCII_ACTION = re.compile(_ACTION.pattern, re.ASCII)
_LIST = re.compile(r"(?<!\w)(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}\d*)\b")
_STAGES = frozenset({"pretraining", "finetuning", "inference", "validation", "test", "training"})
_DIFFERENCE = frozenset({"rated", "actual", "initial", "optimized"})


@dataclass(frozen=True)
class Objective:
    part: QuestionPart
    terms: frozenset[str]
    pairs: frozenset[tuple[str, str]]
    measures: tuple[re.Pattern, ...]
    details: frozenset[str]
    fields: frozenset[str]
    translated: tuple[frozenset[str], ...]

    @classmethod
    def from_part(cls, part: QuestionPart) -> Objective:
        terms = part.keywords - _GENERIC
        return cls(part, terms, frozenset(zip(part.direct, part.direct[1:])),
                   tuple(rx for kinds, rx in _MEASURE_TYPES if kinds & terms
                         and ("modulation" not in terms or part.asks_for_value)), terms & _SETTING,
                   requested_fields(part), local_concepts(part) if not part.text.isascii() else ())


_DIGIT = re.compile(r"\d")
_SETUP = re.compile(
    r"(?m)^[ \t]*(?:\d+(?:\.\d+)*\.?[ \t]+)?(?:implementation(?: details)?|training (?:details|setup)|"
    r"experimental setup|parameter settings|实现细节|训练设置|实验设置)[ \t]*[.:：]?[ \t]*$", re.I,
)
_REFERENCE_SUFFIX = re.compile(r"\b(?:figure|fig|table|eq|section|sec)\.$", re.I)


def _has_action(region: str) -> bool:
    if region.isascii():
        return bool(_ASCII_ACTION.search(region.lower()))
    return bool(_ACTION.search(region) or _ACTION_ZH.search(region))


def _feature(body: str) -> tuple[str, tuple[str, ...]]:
    plain = without_references(_FIGURE, body, " ") if _DIGIT.search(body) else body
    return plain, tuple(concepts(_words(plain)))


def passage_features(text: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Keep technical terms near values. Reuse only complete, independent sentence features."""
    previous = ""
    prior = None
    features = []
    for sentence in SENTENCE_SPLIT.split(text[:6000]):
        if BLOCK_BOUNDARY.search(sentence):
            previous, prior = "", None
            continue
        sentence = " ".join(sentence.split())
        first = None
        for i in range(0, len(sentence), 260):
            body = sentence[i:i+350]
            if len(body) < 10:
                continue
            current = _feature(body)
            features.append(current)
            if i:
                continue
            first = current
            if previous and len(previous) + len(body) <= 340:
                # Across a blank line a reference number or a split term
                # ("warm up") can interact. Tokenize those pairs as before.
                if (prior and previous.endswith((".", "!", "?", "。", "！", "？"))
                        and not _REFERENCE_SUFFIX.search(previous, max(0, len(previous) - len("section.")))):
                    features.append((prior[0] + " " + current[0], prior[1] + current[1]))
                else:
                    features.append(_feature(previous + " " + body))
        previous, prior = sentence, first
    return tuple(features)


def _score_region(goal: Objective, region: str, common: frozenset[str], pairs: set[tuple[str, str]],
                  phases: frozenset[str], number: bool, action: bool) -> float:
    part = goal.part
    direct = common.intersection(part.direct)
    specific = common.difference(part.names)
    if not specific:
        return 0
    value = len(specific) + len(direct) * 0.4 + 1.6 * len(goal.pairs & pairs)
    # When comparing named subjects, a method and the requested property
    # in one sentence carry more information than a list of method names.
    if (len(part.names) >= 2 and direct.intersection(part.names)
            and any(a in specific and b in specific for a, b in goal.pairs & pairs)
            and not SENTENCE_SPLIT.search(region)
            and re.search(r"\b(?:compare|contrast)\b|比较|对比", part.text, re.I)):
        value += 3
    # Unlike the query, the English sentence cannot repeat Chinese bigrams.
    # Reward independent translated concepts together, not a union over the block.
    if len(common) >= 3 and len(goal.translated) >= 3 and not SENTENCE_SPLIT.search(region):
        count = sum(bool(g & common) for g in goal.translated)
        if count >= 3:
            value += count
    if part.conditions & phases:
        value += 2
    for family in (_STAGES, _DIFFERENCE):
        if family & part.conditions and family & phases and not family & phases & part.conditions:
            value *= 0.65
    if part.numeric or goal.details or goal.measures:
        if number:
            value += 1
            if goal.details & common and _ASSIGN.search(region):
                value += 1.5
            if any(p.search(region) for p in goal.measures):
                value += 5 if len(common) >= 2 else 3
                # An explicit operating value outweighs a capacity claim.
                # Credit both conditions only for two readings of the same
                # device in one sentence, using the same checks as allocation.
                if "actual" in part.conditions & phases and not SENTENCE_SPLIT.search(region):
                    value += 2
                    if ("rated" in part.conditions & phases and
                            common & paired_measurement_subjects(region, goal.measures)):
                        value += 2
                if (len(common) == 1 and not common & {"accuracy", "error", "fraction", "percent", "percentage"}
                        and any(kinds & common and rx.search(region) for kinds, rx in _MEASURE_TYPES)):
                    # The quantity name and compatible unit are both present,
                    # even if the subject is only named in the title.
                    value += 3
            if part.quantity and re.search(r"\bhow many\b|多少个|几个", part.text, re.I) and re.search(
                r"\b[a-zA-Z]\s*=\s*\d+\s+[A-Za-z]", region
            ) and len(common) >= 2:
                value += 4
        elif part.numeric:
            value *= 0.75
    # A bound stated for this subject is stronger than the number of
    # trials, a citation or a value in a neighbouring sentence.
    if (len(specific) >= 2 and not specific.isdisjoint(_BOUND_TERMS)
            and not SENTENCE_SPLIT.search(region) and (bound := _BOUND_VALUE.search(region))
            and (bound[1] or bound[2]).casefold() in specific):
        value += 3
    if "dataset" in common and "benchmark" in common:
        value += 4
    if "corpus" in common or "dataset" in common:
        value += min(2, len(set(_LIST.findall(region))))
    if action:
        value += 0.75
    if number and goal.fields and goal.details & common:
        value += 1.5 * parameter_support(goal.fields, region)
        # Favor the complete settings reported together by the authors.
        # A chunk ending in the middle of a value may overlap a complete one.
        if (len(goal.fields) >= 2 and region.endswith((".", "。"))
                and not SENTENCE_SPLIT.search(region) and complete_settings(goal.fields, region)):
            value += 6
        # For a comparison across phases, an assignment in a named setting
        # is more specific than two phases listed in the same paragraph.
        stages = part.conditions & _STAGES
        if (len(stages) >= 2 and len(stages & phases) == 1 and part.names and set(part.names) <= common
                and field_value(goal.fields, region)):
            value += 3
    value += detail_bonus(part, common, region)
    # A flattened matrix of numbers can appear to assign several different
    # values to one quantity. Prefer equally relevant prose if available.
    if number and goal.measures and len(_VALUE.findall(region)) >= 12 and not re.search(r"\btable\b|表", part.text, re.I):
        value *= 0.75
    # Distinguish narrative citations from parenthesized attribution of
    # the method the authors actually used.
    if ("et al" in region and re.search(r"\b[A-Z][\w-]+ et al\.?\s+[a-z]", region)
            and not action and not re.search(
                r"\b(?:et al|review|cited|previous|earlier|other|prior work)\b|相关工作|前人|先前", part.text, re.I,
            )):
        value *= 0.75
    return value


def regional_scores(
    parts: list[QuestionPart], rows: list[dict], weights: list[dict[str, float]], *, features=passage_features,
) -> list[list[float]]:
    objectives = [Objective.from_part(p) for p in parts]
    prompt = " ".join(p.text for p in parts)
    wanted = set().union(*(g.terms for g in objectives))
    scores = []
    # Use the same experiment in an unambiguous follow-up, including
    # the existing discount for measurements of a different one.
    named_ids = {s.casefold(): s for s in EXPLICIT_IDENTIFIER.findall(prompt)}
    identifiers = [
        set(EXPLICIT_IDENTIFIER.findall(p.text)) or {named_ids[name] for name in p.context if name in named_ids}
        for p in parts
    ]
    allow_refs = any(re.search(r"\b(?:references?|bibliography|cit(?:es?|ed|ations?))\b|参考文献|引用", p.text, re.I) for p in parts)
    tied = {i for i, hints in enumerate(weights) if hints and len(parts[i].names) == 1
            and list(hints.values()).count(max(hints.values())) > 1}
    for hit in rows:
        best = [0.0] * len(objectives)
        source = candidate_identity(hit)[0]
        if not source or (hit.get("meta") or {}).get("evidence_ready") is False:
            scores.append(best)
            continue
        body = ranking_body(hit, prompt)
        if not body or (not allow_refs and bibliography_fragment(body)):
            scores.append(best)
            continue
        for plain, tokens in features(body[:6000]):
            matches = wanted.intersection(tokens)
            if not matches:
                continue
            # Only inspect conditions or numbers for a matching question
            # that uses them. Each region can serve several questions.
            pairs = phases = number = None
            for i, goal in enumerate(objectives):
                common = goal.terms & matches
                if not common or common.issubset(goal.part.names):
                    continue
                if pairs is None:
                    pairs = set(zip(tokens, tokens[1:]))
                    action = _has_action(plain)
                if phases is None and goal.part.conditions:
                    phases = settings(plain)
                if number is None and (goal.part.numeric or goal.details or goal.measures):
                    number = bool(_DIGIT.search(plain) and _VALUE.search(plain))
                value = _score_region(goal, plain, common, pairs, phases or frozenset(), bool(number), action)
                if (len(goal.fields) >= 2 and number and value >= 10 and not SENTENCE_SPLIT.search(plain)
                        and complete_settings(goal.fields, plain) and (setup := _SETUP.search(body[:6000]))
                        and plain in body[setup.end():6000]):
                    value += 2
                # A figure caption or a later experiment in the same
                # chunk cannot identify a measurement in another region.
                if (identifiers[i] and value >= 7 and goal.part.asks_for_value
                        and not SENTENCE_SPLIT.search(plain)
                        and identifiers[i].intersection(EXPLICIT_IDENTIFIER.findall(plain))):
                    value *= 1.45
                best[i] = max(best[i], value)
        observed = set(EXPLICIT_IDENTIFIER.findall(body[:6000])) if any(identifiers) else set()
        for i, hints in enumerate(weights):
            # An already strong local match can refer to an identifier
            # introduced by the section heading instead of repeating it.
            if (identifiers[i] and observed and not identifiers[i] & observed
                    and parts[i].asks_for_value and not allow_refs):
                best[i] *= 0.75
            if (best[i] >= 6 and len(parts[i].names) == 1 and not identifiers[i]
                    and not parts[i].numeric and parts[i].names[0] in body[:6000].casefold().split()):
                best[i] *= 1.2
            if i not in tied:
                best[i] *= 1 + 0.11 * min(12, hints.get(source, 0))
        scores.append(best)
    return scores


def reorder(
    parts: list[QuestionPart], rows: list[dict], scores: list[list[float]], order: list[int],
    limit: int, slots: dict[str, tuple[int, int]], *, hints: list[dict[str, float]] | None = None,
) -> list[int]:
    """Protect the lead, then admit a stronger answer to an underrepresented part."""
    ranked = order.copy()
    keys = [candidate_identity(h)[0] for h in rows]
    groups = [slots.get(k) for k in keys]
    winners = []
    for j in range(len(parts)):
        index = max(ranked, key=lambda i: scores[i][j])
        value = scores[index][j]
        if value >= 7:
            winners.append((j, index, value))
    protected = {i for _, i, _ in winners}
    reserved: dict[int, set[int]] = {}
    linked = (linked_measurements(parts, rows, order[:limit * 2])
              if not slots and len(winners) > 1 and len(set(keys)) > 1 else {})
    identifiers = {s.casefold() for p in parts for s in EXPLICIT_IDENTIFIER.findall(p.text)}
    observed = {i: {s.casefold() for s in EXPLICIT_IDENTIFIER.findall(rows[i]["text"][:6000])} & identifiers
                for i in ranked} if identifiers else {}
    # A short follow-up can specify a phase or a named setting across two
    # sentences. Do not discard the last complete lexical match in its paper
    # for a higher score on a different part, even in a large mixed library.
    required = [
        words for p in parts if p.conditions or (p.names and p.numeric)
        if len(words := {w for w in p.keywords - _GENERIC if w.isascii() and not w.isdecimal()}) >= 2
    ]
    literals: dict[int, set[str]] = {}

    def contains(i: int, words: set[str]) -> bool:
        if i not in literals:
            literals[i] = set(concepts(_words(rows[i]["text"][:6000])))
        return words <= literals[i]

    def answered_elsewhere(column: int, prior: int) -> bool:
        # An incidental term in this paper must not reserve a place for a
        # named question already answered by its own paper in the basket.
        names = parts[column].names
        if not slots or not hints or not names or scores[prior][column] >= 7:
            return False
        weights = hints[column]
        peak = max(weights.values(), default=0)
        if peak < 6 or list(weights.values()).count(peak) != 1 or weights.get(keys[prior]) != 0:
            return False
        return (not any(contains(prior, {name}) for name in names)
                and any(c == column and groups[i] and groups[i] != groups[prior]
                        and weights.get(keys[i]) == peak and i in ranked[:limit]
                        for c, i, _ in winners))

    for j, winner, value in winners:
        group = groups[winner]
        if slots and group is None:
            continue
        peers = [i for i in ranked if groups[i] == group][:(group[1] if group else limit)]
        if not peers or winner in peers or value < max(scores[i][j] for i in peers) * 1.08:
            continue
        for column in range(len(parts)):
            if column != j:
                prior = max(peers, key=lambda i: scores[i][column])
                if scores[prior][column] >= 3 and not answered_elsewhere(column, prior):
                    reserved.setdefault(prior, set()).add(column)
        # Replace a provisional mention only for the same linked question.
        # A passage reserved by another question stays in the top set.
        available = [i for i in peers if i not in protected and i != order[0]
                     and (not observed.get(i) or not observed[i].difference(
                         observed[winner], *(observed[p] for p in peers if i != p)))]
        named = bool(not slots and hints and len(hints[j]) > 1 and (peak := max(hints[j].values())) >= 6
                     and hints[j].get(keys[winner]) == peak and list(hints[j].values()).count(peak) == 1)
        options = [i for i in available if i not in reserved or (
            reserved[i] == {j} and (named or linked.get(j) == keys[winner])
        )]
        if slots and not options:
            # A full basket quota can consist entirely of provisional
            # answers. Only transfer a reservation within the exact source,
            # improving every reserved part without weakening any other.
            options = [i for i in available if keys[i] == keys[winner]
                       and all(a >= b for a, b in zip(scores[winner], scores[i]))
                       and all(scores[winner][col] > scores[i][col] for col in reserved[i])
                       and (not observed.get(i) or observed[i] <= observed[winner])]
        if not options:
            continue
        # When source evidence is decisive, try the next replaceable slot
        # if the weakest one still supplies a unique setting.
        targets = sorted(options, key=lambda i: max(scores[i]) + 6 / (1 + ranked.index(i)))
        for target in targets if named else targets[:1]:
            if max(scores[target]) > 0.9 * value:
                # High scores on a different part are usually worth keeping.
                # A named challenger may take this slot only if one remaining
                # passage in the same paper covers every part at least as well.
                if not named or not keys[target] or not any(
                    i != target and keys[i] == keys[target]
                    and all(a >= b for a, b in zip(scores[i], scores[target]))
                    for i in peers
                ):
                    continue
            if not any(contains(target, words) and not any(
                i != target and (keys[i] == keys[target] or named and i == winner and words <= parts[j].keywords)
                and contains(i, words) for i in [*peers, winner]
            ) for words in required):
                break
        else:
            continue
        at, other = ranked.index(target), ranked.index(winner)
        ranked[at], ranked[other] = winner, target
        if at >= 3 and not observed.get(ranked[2]):
            ranked.insert(2, ranked.pop(at))
    # Preserve a passage that answers several parts when adding another
    # measurement from the same paper. Otherwise the source diversity pass
    # can make room for a second, unrelated paper ahead of both answers.
    if not slots and len(winners) >= 3 and len({keys[i] for i in ranked[:limit]}) > 1:
        leads = [i for _, i, _ in winners if i in ranked[:limit]]
        # If every part has its own winner from one work, show those
        # before a second general mention in a different work. Keep the
        # BM25 lead, the hit set and the relative rank of each group.
        if (len(leads) == len(parts) and len(set(leads)) >= 3 and len({keys[i] for i in leads}) == 1
                and keys[ranked[0]] != keys[leads[0]] and hints
                and any(terms.get(keys[leads[0]], 0) >= 6 for terms in hints)):
            ranked[1:limit] = sorted(ranked[1:limit], key=lambda i: i not in protected)
            return ranked
        for i in leads:
            if leads.count(i) < 2 or i == ranked[0]:
                continue
            others = [k for k in leads if keys[k] == keys[i] and k != i and k != ranked[0]]
            if others:
                for k in (i, others[0]):
                    ranked.remove(k)
                ranked[1:1] = [i, others[0]]
                break
    return ranked


_INTRODUCE = re.compile(r"\bwe (?:design|propose|introduce|present|define)\b|我们(?:提出|设计|定义)", re.I)
_TABLE_INTENT = re.compile(r"\b(?:tables?|rows?|columns?|scores?|metrics?|figures?)\b|表格|得分|分数|指标", re.I)


def _prefer_comparison_prose(
    parts: list[QuestionPart], rows: list[dict], ranked: list[int],
    scores: list[list[float]], limit: int, features: Callable,
) -> None:
    """A score table naming two methods cannot explain their relationship."""
    for pos, idx in enumerate(ranked[1:limit], 1):
        text = str(rows[idx].get("text") or "")[:6000]
        if any(scores[idx]) or len(_VALUE.findall(text)) < 12:
            continue
        source = candidate_identity(rows[idx])[0]
        for part in parts:
            terms = set(part.names).intersection(_words(text))
            if len(terms) < 2:
                continue
            for j, other in enumerate(ranked[limit:], limit):
                row = rows[other]
                if candidate_identity(row)[0] != source or (row.get("meta") or {}).get("evidence_ready") is False:
                    continue
                body = ranking_body(row, part.text)
                if not body or bibliography_fragment(body):
                    continue
                if any(len(tokens) >= 10 and len(terms.intersection(tokens)) >= 2
                       and (verb := _INTRODUCE.search(sentence)) and terms.intersection(_words(sentence[verb.end():]))
                       and len(_VALUE.findall(sentence)) < 12
                       for sentence, tokens in features(body[:6000])):
                    ranked[pos], ranked[j] = other, idx
                    return


def focused_candidates(
    query: str, retriever: BM25Retriever, hits: list[dict], scores: list[float], order: list[int], *,
    top_k: int, slots: dict[str, tuple[int, int]], full_library: bool = False, current_paper: bool = False,
) -> tuple[list[dict], list[float], list[int]]:
    """A supplement can compete for a slot but may not increase the external result limit."""
    parts = question_parts(query)
    if not parts or not 3 <= top_k <= 20 or not 2 <= len(hits) <= 160:
        return hits, scores, order
    extra, hints = retriever.paper_candidates(parts, hits, order, top_k)
    if not hints:
        return hits, scores, order
    rows = [*hits, *extra]
    values = regional_scores(parts, rows, hints, features=retriever.passage_features)
    spans = rank_page_spans(parts, rows, values, hints)
    columns = phase_columns(parts, rows, values, hints)
    objectives = parts + [parts[j] for j, _ in columns]
    sources = hints + [hints[j] for j, _ in columns]
    support = [v + [c[i] for _, c in columns] for i, v in enumerate(values)] if columns else values
    ranked = reorder(objectives, rows, support, [*order, *range(len(hits), len(rows))], top_k, slots, hints=sources)
    if slots and len(columns) == 1:
        j, paired = columns[0]
        lead_with_phases(rows, ranked, [row[j] for row in values], paired, top_k, slots, set(spans))
    if full_library and not slots and not columns and not spans:
        ranked = prefer_subject_matches(query, parts, rows, values, ranked, top_k, hints, _GENERIC)
        if promotion := prefer_report(query, parts, rows, values, ranked, top_k):
            old, new, sentence = promotion
            a, b = ranked.index(old), ranked.index(new)
            ranked[a], ranked[b] = new, old
            start = rows[new]["text"].index(sentence)
            spans[new] = PageSpan(start, start + len(sentence))
    comparisons = [p for p in parts if len(p.names) >= 2 and not _TABLE_INTENT.search(p.text)
                   and re.search(r"\b(?:compare|contrast)\b|比较|对比", p.text, re.I)]
    if not slots and comparisons and not EXPLICIT_IDENTIFIER.search(query):
        _prefer_comparison_prose(comparisons, rows, ranked, values, top_k, retriever.passage_features)
    if not slots and len(hints[0]) == 1 and all(candidate_identity(row)[0] in hints[0] for row in rows):
        ranked = balance_methods(parts, method_requests(query), rows, ranked, top_k)
        if current_paper and not full_library and not spans and not columns:
            before = set(ranked[:top_k])
            ranked = prioritize_method_claim(query, rows, ranked, top_k, values)
            spans = reserve_answer(query, rows, ranked, top_k, values, set(ranked[:top_k]) - before)
    if full_library and not slots and not spans and not _TABLE_INTENT.search(query):
        ranked = prefer_named_settings(query, parts, rows, values, ranked, top_k, hints)
        if not columns:
            ranked = prefer_introduced_subject(query, parts, rows, values, ranked, top_k, hints)
    if spans:
        for i in ranked[:top_k]:
            if i in spans:
                rows[i] = {**rows[i], "_page_span": spans[i]}
        hits = rows[:len(hits)]
    if not extra or all(i < len(hits) for i in ranked[:top_k]):
        return hits, scores, [i for i in ranked if i < len(hits)]
    # Never compare the raw score for a short field lookup to a full prompt.
    # The rank fusion is by full source+chunk identity and never mutates the index.
    promoted = [rows[i] for i in ranked[:top_k] if i >= len(hits)]
    merged, weights = merge_expanded_results(
        [(hits, scores, ""), (promoted, [], "")], top_k=len(hits)+len(promoted), weights=[1.0, 0.75],
    )
    indices = {candidate_identity(row): i for i, row in enumerate(merged)}
    result = [indices[key] for i in ranked if (key := candidate_identity(rows[i])) in indices]
    return merged, weights, list(dict.fromkeys(result))
