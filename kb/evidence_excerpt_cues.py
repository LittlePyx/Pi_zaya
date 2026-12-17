"""Extract sentence-level cues from the original visible passage and its own source metadata."""
from __future__ import annotations

import re
from dataclasses import dataclass

from kb.evidence_fields import detail_bonus, field_value, requested_fields, without_references
from kb.evidence_questions import (
    QuestionPart, _MEASUREMENT, _MEASURE_TYPES, concepts, excerpt_words, settings,
)
from kb.excerpt_boundaries import ELLIPSIS, SENTENCE_SPLIT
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
