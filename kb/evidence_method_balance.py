"""Allocate a single paper's existing BM25 matches across independent questions."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from kb.evidence_coverage import bibliography_fragment, ranking_body
from kb.evidence_methods import MethodHints, asks_crowd_use, method_keywords, reports_crowd_work
from kb.evidence_questions import QuestionPart, _words, concepts
from kb.evidence_method_statements import asks_sample_count, declared_roles, requested_role, sample_count
from kb.excerpt_boundaries import SENTENCE_SPLIT
from kb.retrieval_source_scope import source_path_key

_BACKGROUND = frozenset(
    "who when what how they kind type paper study article author work proposed approach model system "
    "method result task experiment according dataset data train specific new only any some their over "
    "during before after if without as well given at different".split()
)
_SIZE_WORDS = frozenset("size number amount large big count".split())
_WEAK = _BACKGROUND | _SIZE_WORDS | frozenset("have present discuss particular main general existing previous way".split())
_FUTURE = re.compile(r"\b(?:future work|plan to|intend to|related work|prior work|previous studies)\b|未来工作|相关工作", re.I)
_REPORT = re.compile(r"\b(?:we|our|table|figure|specifically|including)\b|本研究|我们|如图|如表", re.I)
_FORMS = {term: group[0] for group in (
    ("dataset", "corpus", "database", "benchmark"),
    ("evaluate", "evaluation", "evaluated", "evaluating"),
    ("metric", "measure", "criterion", "criteria"), ("accuracy", "accurate", "accurately"),
    ("method", "approach", "approaches", "technique"),
    ("example", "instance", "sample"),
    ("annotate", "annotation", "annotating", "annotator", "annotated"),
    ("generate", "generation", "generated", "generating"), ("predict", "prediction", "predicted", "predicting"),
    ("agree", "agreed", "agreement", "agreeing"), ("perform", "performed", "performing"),
    ("collect", "collected", "collection", "collecting"), ("learn", "learning", "learned"),
    ("outperform", "outperformed", "outperforming"), ("implement", "implementation", "implemented"),
    ("encode", "encoding", "encoded"), ("embed", "embedding", "embedded"),
    ("segment", "segmentation", "segmented"), ("translate", "translation", "translated", "translating"),
    ("retrieve", "retrieval", "retrieved", "retrieving"), ("construct", "constructed", "construction"),
) for term in group}
_ACTION = re.compile(
    r"\b(?:we (?:use|implement|adopt|train|evaluate|employ|choose|conduct|select|collect|test)|"
    r"our (?:experiments?|evaluation|setup|results?|system))\b|我们(?:采用|使用|评估|训练)|本实验", re.I,
)
_SIZE = re.compile(r"\b(?:[1-9]\d{2,}|[1-9]\d*(?:[.,]\d+)?\s*(?:[kKmM]|million|thousand)|\d+(?:[,.]\d+)+)\b")
_ASK_SIZE = re.compile(r"\bhow (?:many|big|large|much)|\b(?:size|number|amount)\b|多少|规模|数量", re.I)
_CONTROL = re.compile(
    r"\b(?:we compare|compared? (?:to|with)|previous (?:methods|models|systems)|state[ -]of[ -]the[ -]art|comparison)\b|与.{1,16}比较", re.I,
)
_COLLECTION = re.compile(r"\b(?:(?:training|test|validation|development|dev) set|data sets?|data collection|"
                         r"(?:training|labeled) data|train and test)\b|训练集|测试集|验证集|语料库", re.I)
_NAMES = re.compile(r"\b(?:[A-Z][a-z]+(?=[ ,;/()–-]+[A-Z][a-z]+)|[A-Z][A-Za-z]*[A-Z][A-Za-z0-9-]+)\b")
_ENUMERATION = re.compile(r"\b[A-Z][a-z]{2,}\b(?=\s*(?:[,;/–-]|\band\b)\s*[A-Z][a-z])")


def _terms(text: str) -> list[str]:
    words = [_FORMS.get(w, w) for w in concepts(_words(text))]
    # Only match long regular participles with one another. A truncated
    # stem must never collide with a literal acronym, name or base verb.
    return [w[:-2] + "ing" if len(w) >= 8 and w.endswith("ed") and w.isalpha() and w not in _WEAK
            else w for w in words]


def distinctive_terms(text: str) -> set[str]:
    return set(_terms(text)) - _WEAK


def study_voice(body: str, hints: MethodHints) -> tuple[int, int]:
    action = int(hints.owned) + bool(_ACTION.search(body))
    report = int(bool(_REPORT.search(body))) - int(bool(_FUTURE.search(body)))
    return action, report


@dataclass(frozen=True)
class _Passage:
    pairs: set[tuple[str, str]]
    action: int
    size: bool
    data: float
    metrics: int
    results: int
    controls: int
    enumeration: int
    counts: Counter[str]
    samples: bool
    voice: int
    roles: set[str]
    crowd_work: bool

    @classmethod
    def read(cls, body: str, *, statements: bool, crowd: bool = False) -> _Passage:
        if bibliography_fragment(body):
            body = ""
        words = _terms(body)
        hints = MethodHints.read(body)
        action, report = study_voice(body, hints)
        data = min(3, hints.data) + ("dataset" in words) + bool(_COLLECTION.search(body))
        return cls(
            set(zip(words, words[1:])),
            action, bool(_SIZE.search(body)),
            data + 0.35 * min(3, len(set(_NAMES.findall(body)))), hints.metrics,
            min(4, hints.comparison) + bool(hints.metrics) + ("%" in body),
            hints.baseline + bool(_CONTROL.search(body)), min(3, len(_ENUMERATION.findall(body))),
            Counter(words), sample_count(body), report,
            declared_roles(body) if statements else set(),
            crowd and any(reports_crowd_work(sentence) for sentence in SENTENCE_SPLIT.split(body)),
        )


def _scores(
    part: QuestionPart, request: tuple[bool, ...], passages: list[_Passage], idf: dict[str, float],
) -> tuple[list[float], list[float]]:
    """Compare method cues and discriminating terms separately, using the same scoped passages."""
    words = _terms(part.text)
    terms = set(words)
    terms.update(_FORMS.get(w, w) for w in method_keywords(part))
    pairs = set(zip(words, words[1:]))
    dataset, metric, comparison, baseline = request
    dataset = dataset or bool({"dataset", "data"} & terms)
    metric = metric or "metric" in terms
    role = requested_role(part)
    crowd = asks_crowd_use(part)
    sample = asks_sample_count(part.text)
    count = sample or bool(_ASK_SIZE.search(part.text))
    enumerated = bool(terms & {"language", "category", "domain", "dataset"})
    methods, direct = [], []
    for row in passages:
        common = terms.intersection(row.counts)
        if sample and not row.samples:
            # "Filter size" cannot supply a missing dataset size.
            common -= _SIZE_WORDS
        size = row.samples if sample else row.size
        data = row.data * (0.5 if sample and not size else 1)
        support = (dataset * data + metric * row.metrics + comparison * row.results
                   + baseline * row.controls + count * size * (4 if sample else 1) + enumerated * row.enumeration)
        if role in row.roles or (crowd and row.crowd_work):
            support += 4
        overlap = sum(math.sqrt(idf[w]) * (0.4 if w in _BACKGROUND else 1.0) for w in sorted(common))
        phrase = len(pairs & row.pairs)
        methods.append(overlap + phrase + 0.75 * (row.action + support)
                       + 0.5 * bool(common) + 0.5 * bool(common - _BACKGROUND)
                       if common or support >= 2 else 0.0)
        # One strong cue can distinguish between otherwise similar passages.
        # Do not let repetitions of background terms decide the last slot.
        specific = common - _WEAK
        support += dataset * ("dataset" in row.counts) + metric * (0.5 * row.metrics + (not row.metrics and "evaluate" in row.counts))
        if not common and support < 3:
            direct.append(0.0)
            continue
        best = max((idf[w] for w in specific), default=0)
        repeated = sum(math.log(min(5, row.counts[w])) for w in sorted(specific))
        lexical = (0.65 * bool(common) + 0.25 * len(specific) + 0.35 * sum(idf[w] for w in sorted(common))
                   + 0.55 * best + 0.4 * repeated + 0.25 * phrase)
        context = 0.25 * (row.action + row.voice + size)
        direct.append(max(0.0, lexical + context + 0.4 * support))
    if not (terms - _WEAK or any(request) or sample or role and any(role in row.roles for row in passages)):
        direct = []
    return methods, direct


def _allocate(columns: list[list[float]], limit: int, *, reserve: bool) -> list[int]:
    """Share the remaining slots across questions. One passage occupies just one slot."""
    front = [0]
    if reserve:
        for scores in columns:
            leader = max(range(len(scores)), key=scores.__getitem__)
            if leader not in front:
                front.append(leader)
    while len(front) < min(limit, len(columns[0])):
        owned = Counter(max(range(len(columns)), key=lambda j: columns[j][i]) for i in front)
        value, rank = max((score / (1 + 0.35 * owned[j]), -i) for j, column in enumerate(columns)
                          for i, score in enumerate(column) if i not in front)
        if value <= 0:
            break
        front.append(-rank)
    return front


def _order(
    parts: list[QuestionPart], requests: list[tuple[bool, ...]], passages: list[_Passage], limit: int,
) -> list[int]:
    ranks = list(range(len(passages)))
    freq = Counter(word for row in passages for word in row.counts)
    idf = {w: math.log1p(len(passages) / n) for w, n in freq.items()}
    methods, direct = zip(*(_scores(p, r, passages, idf) for p, r in zip(parts, requests)))
    if (all(max(col) >= 2 for col in methods)
            and any(any(r) or p.keywords & {"corpus", "dataset", "metric", "language", "domain", "data"}
                    or asks_sample_count(p.text) for p, r in zip(parts, requests))):
        columns = []
        for scores in methods:
            peak = max(scores)
            columns.append([value / peak + 0.6 / (1 + 0.6 * rank) if value else 0
                            for rank, value in enumerate(scores)])
        ranks = list(dict.fromkeys([*_allocate(columns, limit, reserve=True), *ranks]))

    if len(ranks) <= limit or any(max(col, default=0) < 1.5 for col in direct):
        return ranks
    # Protect close matches. A challenger from the tail must beat the
    # incumbent on content, not just the raw score from another probe.
    columns = []
    for scores in direct:
        peak = max(scores)
        columns.append([scores[i] / peak + 0.4 / (1 + 0.5 * pos) + 0.1 * (pos < limit)
                        if scores[i] else 0.0 for pos, i in enumerate(ranks)])
    chosen = set(_allocate(columns, limit, reserve=False))
    if len(chosen) < limit:
        return ranks
    # Keep a directly matching training or evaluation phase ahead of a
    # generic description, even when allocation favours the other question.
    phases = {"pretraining", "finetuning", "train", "inference", "validation", "test"}
    for part in parts:
        focus = set(_terms(part.text))
        if not focus & phases or not focus - phases:
            continue
        for pos, i in enumerate(ranks[:limit]):
            if pos not in chosen and focus <= passages[i].counts.keys():
                return ranks
    # The display pass uses visible quotes. Preserve the order of surviving candidates.
    return [ranks[i] for i in sorted(chosen)] + [r for i, r in enumerate(ranks) if i not in chosen]


def balance_methods(
    parts: list[QuestionPart], requests: list[tuple[bool, ...]], rows: list[dict], order: list[int], limit: int,
) -> list[int]:
    """Keep the lead and method matches unless a stronger answer warrants a scarce slot."""
    if not requests or len(requests) != len(parts) or limit < max(4, len(parts) + 1) or len(order) <= 4:
        return order
    head = order[:48]
    sources = {source_path_key((rows[i].get("meta") or {}).get("source_path")) for i in head}
    if len(sources) != 1 or not all(sources):
        return order
    if any(meta.get("evidence_ready") is False or meta.get("structured_kind") or meta.get("local_phrase_match")
           or meta.get("citation_plan_evidence_quote") for meta in (rows[i].get("meta") or {} for i in head)):
        return order
    prompt = " ".join(part.text for part in parts)
    statements = any(requested_role(part) for part in parts)
    crowd = any(asks_crowd_use(part) for part in parts)
    passages = [_Passage.read(ranking_body(rows[i], prompt)[:1800], statements=statements, crowd=crowd)
                for i in head]
    ranks = _order(parts, requests, passages, limit)
    return [*(head[i] for i in ranks), *order[len(head):]]
