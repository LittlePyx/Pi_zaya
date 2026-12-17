"""Compare only the text that will be visible. A match is a lexical cue, not a claim of support."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from kb.evidence_fields import (
    SPLITS, complete_settings, detail_bonus, direct_multiplier, field_value, group_entry, group_list, period_phases, requested_fields,
    requests_groups,
    without_references,
)
from kb.evidence_methods import MethodHints, is_method_statement, method_requests
from kb.evidence_questions import (
    QuestionPart, _EXPERIMENT_ID, _MEASUREMENT, _MEASURE_TYPES, excerpt_words, concepts, question_parts, settings,
)
from kb.evidence_visible_details import restore_detail
from kb.excerpt_boundaries import ELLIPSIS, EXPLICIT_IDENTIFIER, SENTENCE_SPLIT, numbered_labels, single_page
from kb.table_index import table_value_text


@dataclass(frozen=True)
class Excerpt:
    source: str
    quote: str
    terms: set[str]
    pairs: set[tuple[str, str]]
    score: float
    measured: bool
    facets: tuple[float, ...]
    whole: bool
    specific: bool
    diagram: bool
    identifiers: frozenset[str]


_NUMERIC = re.compile(
    r"(?<![\w.])(?:\d+(?:,\d{3})*(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)\b"
    r"|[零一二三四五六七八九十百]+(?:个|次|对|组|层|步)|\d\s*[%°±×]", re.I,
)
_REFERENCE = re.compile(
    r"\[\s*\d+[\d,\s–-]*\]|\b(?:figure|fig|table|eq|section|sec)\.?\s*\d+(?:\.\d+)*"
    r"|\b(?:19|20)\d{2}[a-z]?\b", re.I,
)
_BROAD = frozenset("experiment test evaluation result model data paper method study parameter example value change "
                   "comparison more better against any same different provide use how table figure show question "
                   "required require way over at when two three four".split())
_ASSIGNMENT = re.compile(r"\b\w{1,9}\s*=\s*[-+−]?\s*\d|\b(?:used?|set to|employ\w*)\s+\d", re.I)
_CAPTION = re.compile(r"\b(?:figure|fig\.|table)\s*\d+\s*[:.]|(?:表|图)\s*\d+\s*[:：.]", re.I)
_RATIO = re.compile(r"\d+(?:\.\d+)?\s*(?:times\b|fold\b|×|倍)", re.I)
_REFERENCE_REQUEST = re.compile(
    r"\b(?:references?|bibliography|cited|cites?|citation|doi|authors?|journal|publication|related work)\b"
    r"|参考文献|引用|期刊|作者|题录|相关工作", re.I,
)


_VOLUME_PAGES = re.compile(r"\b\d{1,4}(?:\(\d+\))?\s*[,;:]\s*\d+\s*[-–]\s*\d+\s*\((?:19|20)\d{2}\)")
_YEAR_WITH_PAGES = re.compile(r"\b(?:19|20)\d{2}\s*[,;:]\s*\d{1,4}(?:\(\d+\))?\s*[:,]\s*\d+\s*[-–]\s*\d+")


_LIST_HEADING = re.compile(
    r"(?:^|\s+/\s+)(?:supplement(?:ary|al)?\s+)?(?:references?(?: and (?:notes|links))?|bibliography|works cited|参考文献)\s*[:：]?\s*$",
    re.I,
)
_TABLE_REQUEST = re.compile(
    r"(?<![A-Za-z])(?:tables?|tab\.?)(?![A-Za-z])|\b(?:rows?|columns?|cells?)\b"
    r"|表格|表\s*[S\d一二三四五六七八九十]|表[中内注]|行列", re.I,
)


_REFERENCE_DIVIDER = re.compile(
    r"(?im)^[ \t]{0,3}(?:#{1,6}[ \t]*)?(?:(?:\d+|[IVXLCDM]+)[.)]?[ \t]+)?"
    r"(?:references|bibliography|works cited|参考文献|引用文献)[ \t]*[:：.]?[ \t]*\r?$",
)


def bibliography_heading(hit: dict) -> bool:
    """Only inspect the leaf section. A later appendix can have a References parent."""
    meta = hit.get("meta") or {}
    heading = str(meta.get("heading_path") or "").strip()
    if not heading:
        return False
    leaf = heading.rsplit("/", 1)[-1].strip()
    leaf = re.sub(r"^(?:\d+(?:\.\d+)*|[IVXLCDM]+)[.):]? +", "", leaf, flags=re.I)
    return bool(_LIST_HEADING.fullmatch(leaf))


_PINNED = (
    "local_phrase_match", "local_table_row", "structured_kind", "citation_plan_evidence_quote",
    "local_companion_of", "local_page_context_of", "local_symbol_sentence", "local_figure_tag",
    "local_numbered_estimate", "local_equation_image",
)


def fixed_selection(hit: dict) -> bool:
    """Structured targets, companion passages and exact lookups retain their own ordering rules."""
    meta = hit.get("meta") or {}
    return meta.get("evidence_ready") is False or any(meta.get(key) for key in _PINNED)


def ranking_body(hit: dict, prompt: str) -> str:
    """Use content for subquestion competition, keeping original BM25 hits intact."""
    meta = hit.get("meta") or {}
    if bibliography_heading(hit) and not _REFERENCE_REQUEST.search(prompt):
        return ""
    text = str(hit.get("text") or "")[:6000]
    if re.fullmatch(r"\s*#{1,6}[ \t]+[^\n]+\s*", text):
        return ""
    if meta.get("structured_kind") and not _TABLE_REQUEST.search(prompt):
        return table_value_text(text, meta)
    # Legacy chunks can include the final result and the beginning of
    # the reference list. Score only the contiguous prose before a proven
    # divider. The stored passage and explicit bibliography lookups stay intact.
    if ("\n" in text and bibliography_fragment(text) and not _REFERENCE_REQUEST.search(prompt)
            and (divider := _REFERENCE_DIVIDER.search(text)) and bibliography_fragment(text[divider.end():])):
        return text[:divider.start()].rstrip()
    return text


def bibliography_fragment(quote: str) -> bool:
    """Two journal/year/page ranges in a short preview are not two measured results."""
    # Both patterns need a printed year and a page range in each match.
    # Avoid scanning the entire passage twice when two matches are impossible.
    if quote.count("19") + quote.count("20") < 2 or quote.count("-") + quote.count("–") < 2:
        return False
    return len(_YEAR_WITH_PAGES.findall(quote)) >= 2 or len(_VOLUME_PAGES.findall(quote)) >= 2


def _label_block(text: str) -> bool:
    if len(re.findall(r"\b\d+\.\d+\b", text[:250])) >= 10:
        return True
    return len(_NUMERIC.findall(text)) >= 8 and not re.search(
        r"\b(?:is|was|were|use[sd]?|employ\w*|report\w*|measured|result\w*|achieved?)\b|为|是|采用|使用|达到", text, re.I,
    )


@dataclass(frozen=True)
class Cue:
    score: float
    terms: frozenset[str]
    pairs: int
    number: bool
    condition: bool
    value: bool = False
    sentence: str = ""
    technical_phrase: bool = False


_COUNTED = re.compile(
    r"(?<![\w.])\d+(?:,\d{3})*\s+([A-Za-z][\w-]*)\b"
    r"|\b([A-Za-z][\w-]*)\s+(?:of|=)\s+\d+(?!\w)", re.I,
)


_GRID = re.compile(r"(?<!\d)\d+\s*[×x]\s*\d+(?:\s*[×x]\s*\d+)?(?!\d)")


def _counted_terms(value: str, terms: frozenset[str]) -> bool:
    """Require the noun next to a count, not a number elsewhere in the sentence."""
    nouns = terms - {"size", "rate", "ratio", "number", "level", "value", "range", "order", "average"}
    return any(nouns.intersection(concepts(excerpt_words(a or b))) for a, b in _COUNTED.findall(value))


def excerpt_cues(parts: list[QuestionPart], preview: str) -> list[Cue]:
    """Score each part independently, within a single displayed sentence."""
    best = [Cue(0.0, frozenset(), 0, False, False) for _ in parts]
    fields = [requested_fields(p) for p in parts]
    for sentence in SENTENCE_SPLIT.split(preview.replace(ELLIPSIS, "\n\n")):
        value = without_references(_REFERENCE, sentence, " ")
        tokens = concepts(excerpt_words(value))
        words = set(tokens)
        if not words:
            continue
        pairs = set(zip(tokens, tokens[1:]))
        number = bool(_NUMERIC.search(value) or _MEASUREMENT.search(value))
        conditions = settings(value)
        for i, part in enumerate(parts):
            common = part.keywords & words
            if not common:
                continue
            specific = common - _BROAD
            direct = specific.intersection(part.direct)
            phrase_count = sum((a, b) in pairs and (a in specific or b in specific)
                               for a, b in zip(part.direct, part.direct[1:]))
            score = len(specific) + len(direct) * 0.5 + 1.5 * phrase_count
            if len(specific) >= 2:
                score += len(specific.intersection(part.names))
            if part.numeric and number and specific:
                score += 1.0 + 1.5 * any(p.search(value) for kinds, p in _MEASURE_TYPES if kinds & part.keywords)
                if _ASSIGNMENT.search(value) and len(specific) >= 2:
                    score += 2.0
            condition = bool(part.conditions & conditions)
            if condition and specific:
                score += 1
            score += detail_bonus(part, common, value)
            counted = (part.quantity and number and len(specific) >= 2 and not _CAPTION.search(sentence)
                       and part.conditions <= conditions and _counted_terms(value, specific))
            if counted:
                score += 2
            if score > best[i].score:
                quantified = False
                if (part.asks_for_value and number and len(specific) >= 2 and part.conditions <= conditions
                        and not _CAPTION.search(sentence) and len(_NUMERIC.findall(value)) <= 7):
                    units = [pattern for kinds, pattern in _MEASURE_TYPES if kinds & part.keywords]
                    quantified = (any(rx.search(value) for rx in units) if units
                                  else part.quantity and bool(_MEASUREMENT.search(value) or _RATIO.search(value)
                                                              or _ASSIGNMENT.search(value)))
                quantified = quantified or counted or (
                    "resolution" in specific and len(specific) >= 2 and part.conditions <= conditions
                    and bool(_GRID.search(value))
                )
                if fields[i] and len(specific) >= 2 and not counted:
                    quantified = (number and part.conditions <= conditions and not _CAPTION.search(sentence)
                                  and len(_NUMERIC.findall(value)) <= 7 and field_value(fields[i], value))
                topic = specific.difference(part.names, part.context)
                technical_phrase = any(a in topic and b in topic and (a, b) in pairs
                                       for a, b in zip(part.direct, part.direct[1:]))
                best[i] = Cue(score, specific, phrase_count, number, condition, quantified, sentence, technical_phrase)
    return best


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
