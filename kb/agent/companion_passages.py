"""Keep related passages independently locatable inside the existing citation budget."""
from __future__ import annotations

import re
from collections.abc import Iterator

from kb.chinese_answer_slots import AnswerSlot, answer_slots
from kb.chinese_method_evidence import method_targets
from kb.evidence_coverage import Cue, bibliography_fragment, excerpt_cues
from kb.evidence_excerpt_cues import _NUMERIC, _REFERENCE, fixed_selection
from kb.evidence_fields import translated_detail, without_references
from kb.evidence_questions import QuestionPart, _MEASUREMENT, _words, concepts, question_parts, settings
from kb.excerpt_boundaries import (
    BLOCK_BOUNDARY, ELLIPSIS, MAX_PREVIEW, SENTENCE_SPLIT, displayed_excerpt, numbered_labels, single_page,
)
from kb.retrieval_source_scope import source_path_key

from .excerpt_context import detached_cells, prose_ranges, title_or_ticks
from .question_display import direct_excerpt

_UNCERTAINTY = re.compile(r"\d\s*±\s*\d")
_PERCENT = re.compile(r"\d(?:[.,]\d+)?\s*%")
_COMPARISON = re.compile(r"\b(?:better|worse|higher|lower|more|less)\b[^.!?]{0,80}\bthan\b|优于|低于|高于", re.I)
_CONDITION = re.compile(r"^(?:when|if|for each|provided that)\b|^(?:若|如果|当)", re.I)
_TRIVIAL = frozenset("one more less than better how which according method model paper same actual part use".split())


def _supports(sentence: str, parts: list[QuestionPart]) -> set[tuple[int, str]]:
    """Require a distinguishing claim and its object in the very same sentence."""
    kinds = set()
    terms = set(concepts(_words(sentence)))
    names = {name for p in parts for name in p.names}
    for j, part in enumerate(parts):
        common = (part.keywords & terms) - _TRIVIAL
        if len(common) < 2:
            continue
        if (len(parts) >= 3 and part.names and set(part.names) <= common and len(common) >= 3
                and not part.text.isascii()):
            kinds.add((j, "named"))
        if len(parts) == 3 and not part.names and translated_detail(part, terms, sentence):
            kinds.add((j, "detail"))
        if part.keywords & {"uncertainty", "error", "accuracy"} and _UNCERTAINTY.search(sentence):
            # A different parameter, or the same name under a different
            # condition, must not replace the noun phrase the question uses.
            phrases = set(zip(part.direct, part.direct[1:]))
            for clause in re.split(r"[;；]", sentence):
                if match := _UNCERTAINTY.search(clause):
                    prefix = concepts(_words(clause[:match.start()]))
                    if phrases.intersection(zip(prefix, prefix[1:])):
                        kinds.add((j, "uncertainty"))
        if part.conditions & {"actual", "rated"} and _MEASUREMENT.search(sentence):
            for phase in part.conditions & settings(sentence) & {"actual", "rated"}:
                kinds.add((j, phase))
        if (len(names & terms) >= 2 and len(common - names) >= 2 and _COMPARISON.search(sentence)
                and not part.numeric):
            kinds.add((j, "comparison"))
    return kinds


def _additional(
    text: str, quote: str, parts: list[QuestionPart], slots: tuple[AnswerSlot, ...] = (),
) -> Iterator[tuple[tuple[int, str], str]]:
    pos = text.index(quote)
    previous = None
    for a, b in prose_ranges(text):
        sentence = text[a:b].strip()
        if (not (b <= pos or a >= pos + len(quote)) or not 18 <= len(sentence) <= MAX_PREVIEW
                or not sentence.endswith((".", "?", "!", "。", "！", "？")) or BLOCK_BOUNDARY.search(sentence)
                or title_or_ticks(sentence) or detached_cells(sentence) or bibliography_fragment(sentence)):
            previous = None
            continue
        between = text[b:pos] if b <= pos else text[pos + len(quote):a]
        if BLOCK_BOUNDARY.search(between):
            previous = None
            continue
        for j, slot in enumerate(slots):
            if slot.matches(sentence):
                yield (j, "answer"), sentence
        for key in sorted(_supports(sentence, parts)):
            yield key, sentence
        # A conditional distribution needs the preceding sampling rule.
        # Keep both literal sentences, with no omission between them.
        if (previous and _CONDITION.search(sentence) and len(_PERCENT.findall(sentence)) >= 2
                and b - previous[0] <= MAX_PREVIEW and not text[previous[1]:a].strip()
                and text[previous[1]:a].count("\n") < 2):
            prefix = text[previous[0]:previous[1]]
            shared = set(concepts(_words(prefix))) & set(concepts(_words(sentence))) & set(concepts(_words(quote)))
            if _PERCENT.search(prefix) and shared - _TRIVIAL:
                for j, part in enumerate(parts):
                    if part.keywords & {"fraction", "percentage", "percent"} and shared & part.keywords:
                        yield (j, "distribution"), text[previous[0]:b].strip()
        previous = a, b


def _named_followup(
    extra: str, column: int, parts: list[QuestionPart], strengths: list[list[Cue]], parent: list[Cue],
) -> bool:
    """A second answer in this same chunk must cover a different named question."""
    part = parts[column]
    if parent[column].score == max(c.score for c in parent):
        return False
    cue = excerpt_cues([part], extra)[0]
    subject = set(part.names)
    # A list of nouns from other sentences cannot establish a connection.
    if not subject or not subject <= cue.terms or len(cue.terms - subject) < 2 or cue.score < 5:
        return False
    previous = max((row[column].score for row in strengths if subject <= row[column].terms), default=0)
    return cue.score >= previous + 1 and not any(row[column].value for row in strengths)


def _repeated_terms(cues: list[Cue], others: list[list[Cue]], excerpt: str) -> bool:
    if _NUMERIC.search(without_references(_REFERENCE, excerpt, " ")):
        return False
    return all(not cue.terms or any(cue.terms <= row[j].terms and cue.score <= row[j].score for row in others)
               for j, cue in enumerate(cues))


def _redundant(
    cues: list[Cue], others: list[list[Cue]], key: tuple[int, str] | None = None, extra: str = "",
) -> bool:
    for j, cue in enumerate(cues):
        if cue.value:
            return False
        if cue.score < 4 or any(row[j].score >= cue.score for row in others):
            continue
        # An explicit comparison naming both subjects can take the place of
        # a generic mention of the same property, never a different property.
        if key != (j, "comparison") or not cue.terms.issubset(concepts(_words(extra))):
            return False
    return True


_OPEN_PURPOSE = re.compile(r"\b(?:aim|goal|purpose|objective) of$|\bin order to$", re.I)
_RESTRICTION = re.compile(r"\b(?:only|not|never|except|limited to|unless|without|cannot)\b", re.I)
_REFERENT = re.compile(r"\b(?:these|those|this|such|the resulting) ([a-z]{4,})\b", re.I)


def _qualified_prefix(text: str, tail: str, parts: list[QuestionPart]) -> str:
    """An opening fragment needs a full, relevant sentence explaining the restriction."""
    if not re.match(r"^[a-z]{3,}\b", text):
        return ""
    # A geographical abbreviation can occur inside the fragment.
    stops = list(re.finditer(r"[.!?](?=\s+[A-Z]|$)", text[:MAX_PREVIEW + 1]))
    if len(stops) < 2:
        return ""
    prefix = text[:stops[1].end()]
    fragment, clause = prefix[:stops[0].end()], prefix[stops[0].end():]
    names = set(re.findall(r"\b[a-z]{4,}\b", fragment.casefold()))
    if (len(prefix) > MAX_PREVIEW or "\n\n" in prefix or BLOCK_BOUNDARY.search(prefix)
            or not _RESTRICTION.search(clause) or bibliography_fragment(prefix)
            or not any(m[1].casefold() in names for m in _REFERENT.finditer(clause))):
        return ""
    shared = (set(concepts(_words(clause))) & set(concepts(_words(tail)))) - _TRIVIAL
    return prefix if any(len(shared & p.keywords) >= 2 for p in parts) else ""


def _next_page(first: dict, second: dict) -> bool:
    return bool(first.get("source_path") and first["source_path"] == second.get("source_path")
                and first.get("heading_path") == second.get("heading_path")
                and first.get("chunk_id") and second.get("chunk_id") and first["chunk_id"] != second["chunk_id"]
                and single_page(first) and single_page(second)
                and max(len(str(second["page_start"])), len(str(first["page_start"]))) <= 8
                and int(first["page_start"]) + 1 == int(second["page_start"]))


def _adjacent_page_context(
    hits: list[dict], parts: list[QuestionPart], passages: dict, strengths: dict, *, guard: str = "",
) -> list[dict]:
    """Keep separate page citations. Proximity alone cannot establish a continuation."""
    result = hits.copy()
    for i, (text, raw, _) in passages.items():
        if (i >= 4 or not text.endswith(raw) or text != hits[i].get("text")
                or not _OPEN_PURPOSE.search(raw)):
            continue
        first = hits[i]["meta"]
        if first.get("local_excerpt_gaps") or max(c.score for c in strengths[i]) < 6:
            continue
        result[i] = {**hits[i], "meta": {**first, "excerpt_right_clipped": True}}
        tail = SENTENCE_SPLIT.split(raw)[-1]
        choices = []
        for k, (other, _, _) in passages.items():
            second = hits[k]["meta"]
            if k == i or k >= 4 or not _next_page(first, second):
                continue
            if prefix := _qualified_prefix(other, tail, parts):
                choices.append((k, prefix))
        if len(choices) != 1:
            continue
        k, prefix = choices[0]
        if (result[k] is not hits[k] or not _redundant(strengths[k], [strengths[i]])
                or any(c.number or c.condition for c in strengths[k])):
            continue
        if guard and direct_excerpt(guard, hits[k]):
            continue
        retained = set(concepts(_words(prefix)))
        if any(cue.technical_phrase or cue.terms - head.terms - retained
               for cue, head in zip(strengths[k], strengths[i])):
            continue
        meta = dict(hits[k]["meta"])
        meta.pop("local_excerpt_gaps", None)
        meta.update(local_evidence_excerpt=prefix, local_excerpt_joined=True,
                    excerpt_left_clipped=True, excerpt_right_clipped=False, local_page_context_of=i + 1)
        if displayed_excerpt(prefix, meta) == prefix:
            result[k] = {**hits[k], "meta": meta}
    return result


def _incidental_match(
    hit: dict, parts: list[QuestionPart], support: list[list[Cue]],
) -> bool:
    """Only a weak, unrequested background mention can yield a full-library slot."""
    meta = hit.get("meta") or {}
    raw = str(meta.get("local_evidence_excerpt") or "")
    if (len(support) < 3 or not raw or raw not in str(hit.get("text") or "")
            or not meta.get("source_path") or not meta.get("chunk_id")
            or meta.get("evidence_ready") is False or meta.get("structured_kind")
            or meta.get("local_phrase_match") or meta.get("local_companion_of")
            or meta.get("citation_plan_evidence_quote") or meta.get("local_table_row")):
        return False
    names = {name for p in parts for name in p.names}
    if (not names or not names.issubset(t for row in support for cue in row for t in cue.terms)
            or names.intersection(_words(raw))):
        return False
    cues = excerpt_cues(parts, displayed_excerpt(raw, meta) or raw)
    return all(
        not c.value and not c.technical_phrase and (
            c.score < 4 or (not c.number and len(c.terms) == 1 and any(
                c.terms <= peer[j].terms and c.score < peer[j].score for peer in support
            ))
        ) for j, c in enumerate(cues)
    )


def _contains_answer(query: str, slots: tuple[AnswerSlot, ...], text: str) -> bool:
    targets = (*slots, *method_targets(query))
    return any(t.score(s.strip()) for s in SENTENCE_SPLIT.split(text.replace(ELLIPSIS, "\n\n")) for t in targets)


def companion_passages(
    query: str, hits: list[dict], *, full_library: bool = False, current_paper: bool = False,
) -> list[dict]:
    """Reassign an unused or repetitive same-source slot, never count it as another retrieval.

    The caller has already evaluated retrieval confidence. Preserve both the real
    source and chunk ID; each citation will be checked against its own exact text.
    """
    if not 2 <= len(hits) <= 6 or numbered_labels(query):
        return hits
    if current_paper and not full_library:
        from .question_preview import question_previews
        from .question_results import result_previews

        hits = result_previews(query, question_previews(query, hits))
    parts = question_parts(query)
    if not parts:
        return hits
    check_adjacent = any(_OPEN_PURPOSE.search(str(h.get("text") or "")[-24:]) for h in hits[:4])
    split = len(hits) >= 4 and any(
        p.keywords & {"error", "uncertainty", "fraction", "percentage", "percent"}
        or p.conditions & {"actual", "rated"} for p in parts
    )
    named = (current_paper and len(hits) >= 4 and len(parts) >= 3
             and any(p.names and re.search(r"[\u4e00-\u9fff]", p.text) for p in parts))
    detail = (current_paper and len(hits) >= 4 and len(parts) == 3 and query.count("？") == 3
              and not any(fixed_selection(h) for h in hits))
    slots = (answer_slots(query) if current_paper and not full_library and len(hits) >= 4
             and not any(fixed_selection(h) for h in hits) else ())
    if not (check_adjacent or split or named or detail or slots):
        return hits
    passages, sources, strengths, known = {}, {}, {}, set()
    for i, hit in enumerate(hits):
        meta = hit.get("meta") or {}
        text = str(hit.get("text") or "")[:6000]
        raw = str(meta.get("local_evidence_excerpt") or "")
        source = source_path_key(meta.get("source_path"))
        if (not source or not meta.get("chunk_id") or not single_page(meta) or meta.get("structured_kind")
                or meta.get("evidence_ready") is False or meta.get("local_phrase_match")
                or meta.get("citation_plan_evidence_quote") or meta.get("local_companion_of")
                or not raw or raw not in text):
            continue
        shown = displayed_excerpt(raw, meta) or raw
        passages[i] = (text, raw, shown)
        sources[i] = source
        strengths[i] = excerpt_cues(parts, shown)
        for sentence in SENTENCE_SPLIT.split(shown.replace(ELLIPSIS, "\n\n")):
            known.update((source, (j, "answer")) for j, slot in enumerate(slots) if slot.matches(sentence.strip()))
            known.update((source, key) for key in _supports(sentence, parts))
    guard = query if current_paper and not full_library and query.count("？") == 3 else ""
    result = _adjacent_page_context(hits, parts, passages, strengths, guard=guard) if check_adjacent else hits.copy()
    if not (split or named or detail or slots):
        return result
    protected = set()
    if slots:
        protected.update(i for i, (_, _, shown) in passages.items() if _contains_answer(query, slots, shown))
    pairs = 0
    for i, (text, raw, _) in passages.items():
        strong = i < 4 and max(c.score for c in strengths[i]) >= 6
        if (not strong and not slots) or result[i] is not hits[i]:
            continue
        source = sources[i]
        peers = [k for k in passages if sources[k] == source]
        for key, extra in _additional(text, raw, parts, slots):
            if key[1] == "answer":
                slot = slots[key[0]]
                j = parts.index(slot.part)
                if strengths[i][j].score >= max(c.score for c in strengths[i]) and i in protected:
                    continue
            elif not strong:
                continue
            if ((key[1] != "named" and (source, key) in known) or any(extra in passages[k][2] for k in peers)
                    or pairs >= 2):
                continue
            if key[1] == "detail":
                j = key[0]
                if (not detail or strengths[i][j].score == max(c.score for c in strengths[i])
                        or any(strengths[k][j].value for k in peers)):
                    continue
            if key[1] == "named" and not (named and _named_followup(
                extra, key[0], parts, [strengths[n] for n in peers], strengths[i],
            )):
                continue
            alternatives = []
            for k in peers:
                if k == i or k in protected or k < 2 or result[k] is not hits[k]:
                    continue
                cues = strengths[k]
                # Never evict unique strong matches or a measured answer.
                remaining = [strengths[n] for n in peers if n != k]
                if key[1] == "detail" and not _repeated_terms(cues, remaining, passages[k][2]):
                    continue
                if not _redundant(cues, remaining, key, extra):
                    continue
                if guard and direct_excerpt(guard, hits[k], (result[n] for n in peers if n != k)):
                    protected.add(k)
                    continue
                alternatives.append((max(c.score for c in cues), -k))
            if not alternatives and full_library and key[1] == "distribution":
                # A conditional distribution and its sampling rule need
                # independent anchors. Never bridge an intervening qualifier.
                support = [strengths[k] for k in peers]
                for k in range(len(hits) - 1, 0, -1):
                    if (k not in peers and k not in protected and result[k] is hits[k]
                            and _incidental_match(hits[k], parts, support)):
                        alternatives.append((0, -k))
                        break
            if not alternatives:
                continue
            k = -min(alternatives)[1]
            meta = dict(hits[i]["meta"])
            for name in ("local_excerpt_joined", "local_excerpt_gaps", "excerpt_left_clipped", "excerpt_right_clipped"):
                meta.pop(name, None)
            meta.update(local_evidence_excerpt=extra, local_companion_of=i + 1)
            result[k] = {**hits[i], "meta": meta}
            protected.update((i, k))
            pairs += 1
            strengths[k] = excerpt_cues(parts, extra)
            known.add((source, key))
            break
    return result


def _order_page_context(selected: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
    """Keep two already-visible citations together without changing their indices."""
    for n, hit in selected:
        second = hit.get("meta") or {}
        parent = second.get("local_page_context_of")
        if type(parent) is not int or parent == n or not single_page(second):
            continue
        rest = [(i, h) for i, h in selected if i != n]
        for pos, (i, h) in enumerate(rest):
            first = h.get("meta") or {}
            if (i == parent and first.get("excerpt_right_clipped") and second.get("excerpt_left_clipped")
                    and _next_page(first, second)):
                rest.insert(pos + 1, (n, hit))
                return rest
    return selected


def visible_companions(
    query: str, hits: list[dict], selected: list[tuple[int, dict]], *, full_library: bool = False,
    current_paper: bool = False,
) -> list[tuple[int, dict]]:
    """Replace only a weaker same-source repeat. Keep each real citation index."""
    selected = _order_page_context(selected)
    pairs = []
    for n, hit in enumerate(hits, 1):
        meta = hit.get("meta") or {}
        parent = meta.get("local_companion_of")
        if type(parent) is not int or parent == n or not 1 <= parent <= len(hits):
            continue
        original = hits[parent - 1].get("meta") or {}
        keys = ("source_path", "chunk_id", "page_start", "page_end")
        if (all(original.get(k) and original.get(k) == meta.get(k) for k in keys)
                and hit.get("text") == hits[parent - 1].get("text") and single_page(meta)):
            pairs.append((parent, n))
    if not pairs:
        return selected
    required = {i for pair in pairs for i in pair}
    parts = question_parts(query)
    result = selected.copy()
    cues = {}
    for i, hit in enumerate(hits, 1):
        meta = hit.get("meta") or {}
        raw = str(meta.get("local_evidence_excerpt") or "")
        if raw and raw in str(hit.get("text") or ""):
            cues[i] = excerpt_cues(parts, displayed_excerpt(raw, meta) or raw)
    if not parts or not required <= cues.keys():
        return selected
    slots = answer_slots(query) if current_paper and not full_library else ()
    for parent, n in pairs:
        shown = {i for i, _ in result}
        # A distinct answer can stand on its own even if the parent lost
        # the four-way display selection. Keep ordinary paired context intact.
        standalone = not {parent, n} & shown and any(
            t.matches(hits[n - 1]["meta"]["local_evidence_excerpt"]) for t in slots
        )
        if not standalone and len({parent, n} & shown) != 1:
            continue
        new = n if standalone or parent in shown else parent
        source = hits[new - 1]["meta"]["source_path"]
        detail = any(k == "detail" for _, k in _supports(hits[n - 1]["meta"]["local_evidence_excerpt"], parts))
        peers = [i for i in shown & cues.keys() if hits[i - 1]["meta"].get("source_path") == source]
        options = []
        for pos, (i, hit) in enumerate(result):
            if i in required or i not in peers or (standalone and pos == 0):
                continue
            meta = hit["meta"]
            if meta.get("local_phrase_match") or meta.get("structured_kind") or meta.get("citation_plan_evidence_quote"):
                continue
            if slots and _contains_answer(query, slots, meta.get("local_evidence_excerpt", "")):
                continue
            others = [cues[k] for k in [*peers, new] if k != i]
            if _redundant(cues[i], others) and (not detail or _repeated_terms(
                cues[i], others, str(meta.get("local_evidence_excerpt") or ""),
            )):
                if current_paper and not full_library and direct_excerpt(
                    query, hits[i - 1], (hits[k - 1] for k in peers if k != i),
                ):
                    continue
                options.append((max(c.score for c in cues[i]), -pos))
        if not options and full_library and len(_PERCENT.findall(hits[n - 1]["meta"]["local_evidence_excerpt"])) >= 2:
            for pos, (i, hit) in enumerate(result):
                if i not in peers and i not in required and _incidental_match(hit, parts, [cues[k] for k in peers]):
                    options.append((0, -pos))
        if options:
            result[-min(options)[1]] = new, hits[new - 1]
    return result
