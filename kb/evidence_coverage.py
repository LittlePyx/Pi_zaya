"""Compare only the text that will be visible. A match is a lexical cue, not a claim of support."""
from __future__ import annotations

import re
from collections import Counter

from kb.evidence_excerpt_cues import (
    Cue, Excerpt, _ASSIGNMENT, _BROAD, _CAPTION, _NUMERIC, _REFERENCE, _REFERENCE_REQUEST,
    _TABLE_REQUEST as _TABLE_REQUEST, _counted_terms, _label_block, bibliography_fragment,
    bibliography_heading as bibliography_heading, excerpt_cues, fixed_selection as fixed_selection,
    ranking_body as ranking_body,
)
from kb.evidence_fields import (
    SPLITS, complete_settings, direct_multiplier, group_entry, group_list, period_phases, requested_fields,
    requests_groups, without_references,
)
from kb.evidence_library_followup import (
    _PLANNED, _adds_information as _adds_information, _library_follow_up, _plans_only, _recover_phrase,
)
from kb.evidence_methods import MethodHints, method_requests
from kb.evidence_questions import (
    QuestionPart, _EXPERIMENT_ID, _MEASUREMENT, _MEASURE_TYPES, concepts, excerpt_words, question_parts, settings,
)
from kb.evidence_visible_details import restore_detail
from kb.excerpt_boundaries import EXPLICIT_IDENTIFIER, numbered_labels, single_page


_BOUND = re.compile(r"(?:[<>≤≥]=?|\\[lg]eq?)\s*[-+−]?\d+(?:[.]\d+)?")


def _paired_limits(part: QuestionPart, text: str) -> bool:
    """A repeated requested label next to two distinct explicit bounds."""
    if not re.search(r"\bwhich\b|哪些|哪种", part.text, re.I):
        return False
    phrases = set(zip(part.direct, part.direct[1:]))
    found: dict[tuple[str, str], set[str]] = {}
    start = 0
    for match in _BOUND.finditer(text):
        words = concepts(excerpt_words(text[max(start, match.start() - 40):match.start()]))
        for pair in phrases.intersection(zip(words, words[1:])):
            seen = found.setdefault(pair, set())
            seen.add(match[0])
            if len(seen) > 1:
                return True
        start = match.end()
    return False


def _new_detail(part: QuestionPart, cue: Cue, shown: list[Cue]) -> bool:
    """Allow a distinct measured answer or a previously missing procedure."""
    if part.asks_for_value:
        return cue.value and cue.score >= 4.5 and not any(other.value for other in shown)
    return (cue.technical_phrase and len(cue.terms) >= 3 and cue.score >= 6
            and all(other.score < 4.5 for other in shown))


def _fill_missing_values(
    parts: list[QuestionPart], hits: list[dict], result: list[tuple[int, dict]], candidates: dict[int, Excerpt],
    cues: dict[int, list[Cue]], concepts_by_hit: dict[int, set[str]], *, full_library: bool, settings_rows: set[int],
) -> None:
    """Give an unanswered measurement a slot when another aspect has duplicate background."""
    if len(candidates) <= len(result) or not any(part.asks_for_value for part in parts):
        return
    stages = SPLITS | {"inference", "pretraining", "finetuning"}
    wanted = stages & set().union(*(p.conditions for p in parts))
    for j, part in enumerate(parts):
        if not part.asks_for_value:
            continue
        visible = {i for i, _ in result if i in cues}
        options = [i for i in cues if cues[i][j].value and cues[i][j].score >= 4.5]
        if not options or visible.intersection(options):
            continue
        best = max(options, key=lambda i: cues[i][j].score)
        proposed = candidates[best]
        if not any(candidates[i].source == proposed.source for i in visible):
            continue
        moves = []
        for pos, (index, _) in enumerate(result):
            if not pos or index not in candidates or index in settings_rows:
                continue
            current = candidates[index]
            if current.whole or current.diagram or _CAPTION.search(current.quote):
                continue
            same = current.source == proposed.source
            if not full_library and (not same or not _counted_terms(cues[best][j].sentence, cues[best][j].terms)):
                continue
            retained = [i for i in visible if i != index] + [best]
            peers = [i for i in retained if candidates[i].source == current.source]
            # "How many accelerators for inference?" can otherwise keep a
            # second count for training solely because it repeats the model
            # number. Retain that identifier, every term and the requested
            # measurement in a single same-paper preview.
            if current.identifiers:
                observed = stages & settings(current.quote)
                if (wanted and observed and not observed & wanted and not same and len(peers) >= 2
                        and any(current.identifiers <= candidates[i].identifiers
                                and concepts_by_hit[index] <= concepts_by_hit[i]
                                and settings(candidates[i].quote) & wanted
                                and all(not c.value or cues[i][k].value for k, c in enumerate(cues[index]))
                                for i in peers)):
                    moves.append((False, 0, True, False, 0, -pos))
                continue
            strength = max(c.score for c in cues[index])
            generic = strength < 4 and not current.specific and not current.measured
            if not same and not peers and not generic:
                continue
            if any(c.value and not any(cues[i][k].value for i in peers) for k, c in enumerate(cues[index])):
                continue
            # Protect unique subjects and conditions and the only strong
            # evidence for another part of the question. Keep the lead intact.
            lost = concepts_by_hit[index].difference(*(concepts_by_hit[i] for i in retained))
            if any(p.conditions and p.keywords <= concepts_by_hit[index] and not any(
                p.keywords <= concepts_by_hit[i] for i in peers
            ) for p in parts):
                continue
            if not generic and lost:
                # An explicit count for an unanswered part can replace a
                # topic mention from the same paper. Keep every named
                # subject, condition and measurement in the comparison.
                counted = (part.quantity and len(lost) == 1 and not _PLANNED.search(cues[best][j].sentence)
                           and not any(lost.intersection(p.names) or lost & p.conditions for p in parts)
                           and _counted_terms(cues[best][j].sentence, cues[best][j].terms))
                if not same or current.measured or cues[best][j].score < strength + (2 if counted else 3):
                    continue
            if any(c.score >= 4 and max(cues[i][k].score for i in retained) < min(4, c.score * 0.65)
                   for k, c in enumerate(cues[index]) if k != j):
                continue
            if current.measured and (current.specific or lost):
                continue
            moves.append((not generic, len(lost), not same, current.specific, strength, -pos))
        if moves:
            pos = -min(moves)[-1]
            result[pos] = best, hits[best - 1]


def covered_aspects(cues: list[Cue], requests: list[tuple[bool, ...]]) -> set[tuple[int, str]]:
    covered = set()
    for j, cue in enumerate(cues):
        if cue.terms:
            covered.add((j, "topic"))
        if any(requests[j]):
            if cue.terms and MethodHints.read(cue.sentence).strength(requests[j]):
                covered.add((j, "method"))
        elif len(cue.terms) >= 2:
            covered.add((j, "specific"))
            if cue.technical_phrase:
                covered.add((j, "phrase"))
        if cue.condition and cue.terms:
            covered.add((j, "condition"))
        if cue.value:
            covered.add((j, "value"))
    return covered


def _keep_balanced_excerpts(
    prompt: str, original: list[tuple[int, dict]], result: list[tuple[int, dict]], candidates: dict[int, Excerpt],
    cues: dict[int, list[Cue]],
) -> None:
    """Don't trade a balanced single-paper selection for more repeats of a generic keyword."""
    before, after = ({i for i, _ in group} for group in (original, result))
    if (before == after or before != {1, 2, 3, 4} or not before <= candidates.keys()
            or len({candidates[i].quote for i in before}) != len(before)
            or any(candidates[i].diagram or bibliography_fragment(candidates[i].quote) for i in before)
            or _EXPERIMENT_ID.search(prompt) or numbered_labels(prompt)):
        return
    requests = method_requests(prompt)
    if not requests:
        return
    aspects = {i: covered_aspects(cues[i], requests) for i in before | after}

    def coverage(indices: set[int]) -> set[tuple[int, str]]:
        return set().union(*(aspects[i] for i in indices))

    # The four slots already include strong matches for different questions.
    # Change them only to fill a gap without dropping another part or condition.
    previous, proposed = coverage(before), coverage(after)
    if not previous < proposed or not any(kind != "topic" for _, kind in proposed - previous):
        result[:] = original


_OPERATION = re.compile(
    r"\b(?:is|are|was|were) (?:\w+ )?(?:added to|combined with|multiplied by|divided by|"
    r"subtracted from|concatenated with|removed (?:by|using))\b|(?:加到|与.+?相加|从.+?减去)", re.I,
)
_COUNT_SETTING = re.compile(r"\b[a-zA-Z]\s*=\s*\d+\s+[A-Za-z]")
_HOW_MANY = re.compile(r"\bhow many\b|多少个|几个", re.I)


def _direct_answers(parts: list[QuestionPart], cues: list[Cue]) -> set[int]:
    """Evidence in one visible sentence: a measured quantity, assignment or operation."""
    answers = set()
    for j, (p, cue) in enumerate(zip(parts, cues)):
        if not cue.terms:
            continue
        text = cue.sentence
        if (p.asks_for_value and cue.number and any(
            kinds & cue.terms and rx.search(text) for kinds, rx in _MEASURE_TYPES
        )):
            answers.add(j)
        if len(cue.terms) < 2:
            continue
        if p.quantity and _HOW_MANY.search(p.text) and _COUNT_SETTING.search(text):
            answers.add(j)
        if re.search(r"\bhow\b|如何|怎样", p.text, re.I) and _OPERATION.search(text):
            answers.add(j)
    return answers


def _restore_statement(
    parts: list[QuestionPart], hits: list[dict], result: list[tuple[int, dict]],
    candidates: dict[int, Excerpt], cues: dict[int, list[Cue]],
) -> None:
    """Keep a sentence stating the operation over one just referring to it."""
    visible = {i for i, _ in result}
    if not visible <= candidates.keys() or len(candidates) == len(visible):
        return
    direct = {i: _direct_answers(parts, row) for i, row in cues.items()}
    covered = set().union(*(direct[i] for i in visible))
    for i, alt in candidates.items():
        if i in visible or not direct[i] - covered or alt.diagram or bibliography_fragment(alt.quote):
            continue
        if not any(candidates[v].source == alt.source for v in visible):
            continue
        for j in sorted(direct[i] - covered):
            cue = cues[i][j]
            options = []
            for pos, (index, _) in enumerate(result):
                current = candidates[index]
                if not pos or cue.score < 3 or current.diagram:
                    continue
                others = visible - {index}
                if current.identifiers:
                    # A repeated experiment label in a date or introduction
                    # can hide the requested measurement from that same work.
                    # Keep the last label, actual readings and ambiguous cases.
                    if (current.measured or current.specific or not alt.measured
                            or current.identifiers != set(parts[j].names)
                            or not any(current.identifiers <= candidates[k].identifiers for k in others)
                            or any(v.source != alt.source for v in candidates.values())
                            or any(m[0].casefold() not in current.identifiers for v in candidates.values()
                                   for m in EXPLICIT_IDENTIFIER.finditer(v.quote))):
                        continue
                if not direct[index] <= set().union(*(direct[k] for k in others)):
                    continue
                if any(v.value and not any(cues[k][col].value for k in others | {i})
                       for col, v in enumerate(cues[index]) if col != j):
                    continue
                same = current.source == alt.source
                retained = [cues[k] for k in others | {i}]
                redundant = all(v.score < 4 or any(row[col].score >= v.score for row in retained)
                                for col, v in enumerate(cues[index]) if col != j)
                shared = cue.terms.intersection(cues[index][j].terms)
                if not redundant or not (shared or direct[index] or current.identifiers):
                    continue
                if not same and (len(shared) < 2 or not _COUNT_SETTING.search(cue.sentence)):
                    continue
                options.append((not same, -len(shared), max(v.score for v in cues[index]), -pos))
            if options:
                result[-min(options)[-1]] = i, hits[i - 1]
                return


def _complete_named_part(
    parts: list[QuestionPart], hits: list[dict], selected: list[tuple[int, dict]], cues: dict[int, list[Cue]],
    candidates: dict[int, Excerpt],
) -> None:
    """Prefer the requested task and its subject together over a related task."""
    if (not 3 <= len(parts) <= 6 or not len(selected) == 4 < len(hits) <= 6
            or len(cues) != len(hits) or len({v.source for v in candidates.values()}) != 1):
        return
    targets = [(j, set(p.names)) for j, p in enumerate(parts)
               if p.names and re.search(r"[\u4e00-\u9fff]", p.text)]
    if not targets:
        return
    fixed = ("local_companion_of", "local_page_context_of", "local_table_row", "local_figure_tag",
             "local_numbered_estimate", "local_symbol_sentence", "structured_kind")
    if any(any(h["meta"].get(key) for key in fixed) for h in hits):
        return
    shown = {i for i, _ in selected}
    peaks = [max(cues[i][j].score for i in shown) for j in range(len(parts))]
    choices = []
    for i, item in candidates.items():
        meta = hits[i - 1]["meta"]
        if (i in shown or item.diagram or meta.get("excerpt_left_clipped") or meta.get("excerpt_right_clipped")
                or not single_page(meta) or bibliography_fragment(item.quote) or _label_block(item.quote)):
            continue
        for j, names in targets:
            new = cues[i][j]
            if not names <= new.terms or new.score < max(6, peaks[j] + 2):
                continue
            for pos, (k, _) in enumerate(selected[1:], 1):
                old = cues[k][j]
                if (old.score != peaks[j] or not names <= old.terms < new.terms or candidates[k].identifiers
                        or candidates[k].measured or any(c.value for c in cues[k])):
                    continue
                others = (shown - {k}) | {i}
                if all(any(cues[n][col].score >= c.score and c.terms <= cues[n][col].terms for n in others)
                       for col, c in enumerate(cues[k]) if col != j and c.terms):
                    choices.append((new.score - old.score, -i, pos))
    if choices:
        _, neg, pos = max(choices)
        selected[pos] = (-neg, hits[-neg - 1])


def prioritize_coverage(
    prompt: str, hits: list[dict], result: list[tuple[int, dict]], candidates: dict[int, Excerpt],
    *, original: list[tuple[int, dict]], full_library: bool,
) -> None:
    """Replace a redundant preview when a stronger answer is available in the same result set."""
    if not candidates or len(result) < 2:
        return
    parts = question_parts(prompt)
    cues = {i: excerpt_cues(parts, c.quote) for i, c in candidates.items()}
    counts = Counter(c.source for c in candidates.values())
    owners = {name for part in parts for name in part.names}
    source_names = {s: set().union(*(set(c.terms) & owners for c in candidates.values() if c.source == s))
                    for s in counts}
    wanted = set().union(*(p.keywords for p in parts)) - _BROAD
    concepts_by_hit = {i: wanted.intersection(concepts(excerpt_words(item.quote))) for i, item in candidates.items()}
    compare = bool(re.search(r"\b(?:compare|contrast|vs)\b|对比|比较", prompt, re.I))
    table_query = bool(re.search(r"\b(?:table|row|column|cell)s?\b|表格|行列", prompt, re.I))
    # A repeated paper with several relevant passages is a better context
    # for an elliptical follow-up than a lone match on a shared keyword.
    def support(i: int) -> list[float]:
        item = candidates[i]
        topic = source_names[item.source]
        strong = min(2, counts[item.source] - 1)
        quality = 0.7 if _label_block(item.quote) else 1.0
        return [
            quality * cue.score * (1 + strong * 0.1 + 0.35 * bool(topic.intersection((*part.names, *part.context))))
            for part, cue in zip(parts, cues[i])
        ]

    scores = {i: support(i) for i in candidates}
    fields = [requested_fields(p) for p in parts]
    settings_rows = {i for i, row in cues.items() if full_library and not table_query and any(
        c.number and complete_settings(keys, c.sentence) for keys, c in zip(fields, row)
    )}
    if full_library and not table_query:
        periods = set().union(*(p.conditions & SPLITS for p in parts if "year" in p.keywords))
        if len(periods) >= 2:
            # A contents entry or an incidental mention of a data split
            # cannot replace the actual years of all requested periods.
            settings_rows.update(i for i, item in candidates.items() if periods <= period_phases(item.quote))
    inventories = set()
    for j, part in enumerate(parts):
        if requests_groups(part):
            for i, item in candidates.items():
                if group_entry(item.quote) or group_list(item.quote):
                    inventories.add(i)
                    scores[i][j] += 4
    # A table with condition labels next to explicit bounds can be more
    # useful than a paragraph reporting results for those conditions.
    bounds = {i: {j for j, part in enumerate(parts) if cue[j].pairs and _paired_limits(part, candidates[i].quote)}
              for i, cue in cues.items()}
    for i, indices in bounds.items():
        for j in indices:
            scores[i][j] += 4
    answered: dict[int, int] = {}
    if full_library:
        for i, _ in result:
            if i not in candidates:
                continue
            for j, p in enumerate(parts):
                if p.names and set(p.names) <= concepts_by_hit[i] and direct_multiplier(p, candidates[i].quote):
                    answered[j] = i
    for pos in range(len(result) - 1, 0, -1):
        index = result[pos][0]
        current = candidates.get(index)
        if not current or current.whole or current.identifiers or current.diagram or _CAPTION.search(current.quote):
            continue
        shown = {i for i, _ in result}
        others = [i for i in candidates if i in shown and i != index]
        if not others:
            continue
        sources = {candidates[i].source for i in others}
        peers = [candidates[i] for i in others if candidates[i].source == current.source]
        # Do not exchange a paper's only complete parameter statement
        # for another study merely because it names more of the subjects.
        if not peers and index in settings_rows:
            continue
        covered = tuple(max(values) for values in zip(*(scores[i] for i in others)))
        keywords = concepts_by_hit[index].difference(*(concepts_by_hit[i] for i in others))
        duplicate = any(current.pairs <= c.pairs and c.specific for c in peers)
        definition = bool(re.search(r"\b(?:defined?|formula|definition)\b|定义|公式", current.quote, re.I))
        # Bracketed reference ranges are not observed quantities.
        without_refs = without_references(_REFERENCE, current.quote, " ")
        data = bool(_NUMERIC.search(without_refs) or _MEASUREMENT.search(without_refs))
        if any(direct_multiplier(p, current.quote) for p in parts):
            continue
        # If a named count is already explained by a literal multiplier,
        # a second paper merely describing the topic need not take the
        # place of a separate measurement or procedure.
        background = {j for j, i in answered.items() if i in others and cues[index][j].score >= 5
                      and not any(c.value for c in cues[index]) and not _MEASUREMENT.search(without_refs)}
        for j in background:
            keywords -= parts[j].keywords
        labels = _label_block(current.quote) and "|" not in current.quote
        limits = {i for i in candidates if candidates[i].source == current.source and i not in shown
                  and any(cues[index][j].pairs and not any(j in bounds[k] for k in shown if k in bounds)
                          for j in bounds[i])}
        protected = current.specific and current.measured and not duplicate and not ((compare or not table_query) and labels)
        if protected and not limits:
            continue
        # Named objects and the last item of a selected source are protected.
        options = {}
        for i, item in candidates.items():
            if i in shown or any(item.quote == candidates[j].quote for j in shown if j in candidates):
                continue
            if labels and current.specific and current.measured and not compare and item.source != current.source:
                continue
            if (protected or _label_block(item.quote)) and i not in limits:
                continue
            extra = concepts_by_hit[i].difference(*(concepts_by_hit[j] for j in shown if j in candidates))
            if item.source != current.source:
                if not full_library or item.source not in sources:
                    continue
                # A third hit from one paper can be background for an
                # already answered part. Its candidate count alone should
                # not exclude a missing procedure or value in a visible paper.
                if counts[item.source] < counts[current.source] and not (
                    peers and background and any(
                        k not in background and _new_detail(parts[k], cue, [cues[other][k] for other in others])
                        for k, cue in enumerate(cues[i])
                    )
                ):
                    continue
                if background and not any(k not in background and (
                    c.value or (c.technical_phrase and c.score >= 6)
                ) for k, c in enumerate(cues[i])):
                    continue
                if not keywords <= concepts_by_hit[i]:
                    continue
            elif (not keywords <= concepts_by_hit[i] and not (compare and owners & extra and keywords <= owners)
                  and not (definition and item.measured and keywords.intersection(owners) <= item.terms)):
                continue
            if item.diagram and not (item.source == current.source and len(item.terms & owners) >= 2):
                continue
            improvements = [max(a, c) - max(a, b) for a, b, c in zip(covered, scores[index], scores[i])]
            if (full_library and not peers and item.source != current.source
                    and _plans_only(parts, cues[i], improvements)):
                continue
            added_name = compare and bool(owners & extra) and len(item.terms) >= 2
            if min(improvements) < -0.5 and not added_name:
                continue
            gain = sum(improvements) + 2 * added_name
            if item.source == current.source:
                # A source name in a general sentence can score higher than
                # the actual method. Prefer distinct, coherent technical terms.
                novel = max((len(c.terms) for c in cues[i] if c.terms & extra), default=0)
                if not keywords and novel >= 2 and (not data or (not current.specific and not current.measured)
                                                    or labels and novel >= 3):
                    gain += 0.55 * novel
            if (len(counts) >= 2 and counts[item.source] > counts[current.source]
                    and max(scores[i]) >= 6 and (max(scores[i]) > max(scores[index]) * 1.5
                        or (not keywords and item.measured and not current.measured and _ASSIGNMENT.search(item.quote)))):
                gain += 1
            new_answer = gain >= 1.5 and (labels or i in limits or not (data and current.measured))
            if item.source == current.source and not (extra or new_answer or item.measured and not current.measured):
                continue
            if item.source != current.source and current.measured and not extra and current.pairs:
                continue
            # Dataset names are the answer to a "which datasets" question.
            # They need not also occur verbatim in that question.
            inventory = i in inventories and index not in inventories and current.source == item.source
            if gain >= 1 and (inventory or any(
                len(c.terms) >= 2 and (delta > 0 or added_name or c.terms & extra or item.source != current.source)
                for c, delta in zip(cues[i], improvements)
            )):
                options[i] = (gain, item.source == current.source, -i)
        if options:
            best = max(options, key=options.get)
            result[pos] = best, hits[best - 1]
    _fill_missing_values(parts, hits, result, candidates, cues, concepts_by_hit,
                         full_library=full_library, settings_rows=settings_rows)
    if len(counts) == 1 and len(candidates) == len(hits):
        _keep_balanced_excerpts(prompt, original, result, candidates, cues)
    if full_library and not table_query and not numbered_labels(prompt):
        # "Which method did the authors use?" requests primary evidence.
        topic = re.sub(r"\b(?:did|do|have|will|can|could|would|should) (?:the )?authors?\b", "", prompt, flags=re.I)
        if not _REFERENCE_REQUEST.search(topic):
            if len(counts) > 1:
                _library_follow_up(parts, hits, result, candidates, cues, counts, settings_rows | inventories)
            _restore_statement(parts, hits, result, candidates, cues)
            if len(counts) > 1 and not any(bibliography_fragment(c.quote) for c in candidates.values()):
                restore_detail(parts, hits, result, candidates, cues, concepts_by_hit)
                _recover_phrase(parts, hits, result, candidates, cues, counts)
    if _REFERENCE_REQUEST.search(prompt):
        return
    if not full_library and not table_query and not numbered_labels(prompt):
        _complete_named_part(parts, hits, result, cues, candidates)
    # A bibliography can repeat both target phrases in unrelated article
    # titles. Prefer real prose from this same paper when it is available.
    for pos, (index, _) in enumerate(result):
        item = candidates.get(index)
        if not pos or not item or item.identifiers or not bibliography_fragment(item.quote):
            continue
        used = {candidates[i].quote for i, _ in result if i in candidates}
        choices = [i for i, alt in candidates.items() if alt.source == item.source and alt.quote not in used
                   and not alt.diagram and not bibliography_fragment(alt.quote) and not _label_block(alt.quote)
                   and any(len(c.terms) >= 2 for c in cues[i])]
        if choices:
            best = max(choices, key=lambda i: max(scores[i]))
            result[pos] = best, hits[best - 1]
