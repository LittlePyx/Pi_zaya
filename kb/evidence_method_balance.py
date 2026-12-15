"""Allocate a single paper's existing BM25 matches across independent questions."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from kb.evidence_methods import MethodHints
from kb.evidence_questions import QuestionPart, _words, concepts

_BACKGROUND = frozenset(
    "who when what how they kind type paper study article author work proposed approach model system "
    "method result task experiment according dataset data train specific new only any some their over "
    "during before after if without as well given at different".split()
)
_FORMS = {term: group[0] for group in (
    ("dataset", "corpus", "database", "benchmark"),
    ("evaluate", "evaluation", "evaluated", "evaluating"),
    ("metric", "measure", "criterion", "criteria"),
    ("method", "approach", "approaches", "technique"),
    ("example", "instance", "sample"),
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
    return [_FORMS.get(w, w) for w in concepts(_words(text))]


@dataclass(frozen=True)
class _Passage:
    tokens: set[str]
    pairs: set[tuple[str, str]]
    action: int
    size: bool
    data: float
    metrics: int
    results: int
    controls: int
    enumeration: int

    @classmethod
    def read(cls, body: str) -> _Passage:
        words = _terms(body)
        hints = MethodHints.read(body)
        data = min(3, hints.data) + ("dataset" in words) + bool(_COLLECTION.search(body))
        return cls(
            set(words), set(zip(words, words[1:])),
            int(hints.owned) + bool(_ACTION.search(body)), bool(_SIZE.search(body)),
            data + 0.35 * min(3, len(set(_NAMES.findall(body)))), hints.metrics,
            min(4, hints.comparison) + bool(hints.metrics) + ("%" in body),
            hints.baseline + bool(_CONTROL.search(body)), min(3, len(_ENUMERATION.findall(body))),
        )


def _scores(
    part: QuestionPart, request: tuple[bool, ...], passages: list[_Passage], weights: dict[str, float],
) -> list[float]:
    words = _terms(part.text)
    terms = set(words)
    pairs = set(zip(words, words[1:]))
    dataset, metric, comparison, baseline = request
    dataset = dataset or bool({"dataset", "data"} & terms)
    metric = metric or "metric" in terms
    count = bool(_ASK_SIZE.search(part.text))
    enumerated = bool(terms & {"language", "category", "domain", "dataset"})
    out = []
    for row in passages:
        common = terms & row.tokens
        overlap = sum(weights[w] for w in sorted(common))
        support = (dataset * row.data + metric * row.metrics + comparison * row.results
                   + baseline * row.controls + count * row.size + enumerated * row.enumeration)
        if not common and support < 2:
            out.append(0.0)
            continue
        out.append(overlap + len(pairs & row.pairs) + 0.75 * (row.action + support)
                   + 0.5 * bool(common) + 0.5 * bool(common - _BACKGROUND))
    return out


def balance_methods(
    parts: list[QuestionPart], requests: list[tuple[bool, ...]], rows: list[dict], order: list[int], limit: int,
) -> list[int]:
    """Keep the lead, normalize per question, then alternate strong remaining matches.

    Run only for one source and ordinary method questions. The rank prior
    comes from the existing scoped retrieval, not a comparison of BM25
    scores from different probes. No text is synthesized or persisted.
    """
    if not requests or len(requests) != len(parts) or limit < max(4, len(parts) + 1) or len(order) <= 4:
        return order
    if not any(any(r) or p.keywords & {"corpus", "dataset", "metric", "language", "domain", "data"}
               for p, r in zip(parts, requests)):
        return order
    head = order[:48]
    if any(meta.get("evidence_ready") is False or meta.get("structured_kind")
           or meta.get("citation_plan_evidence_quote") for meta in (rows[i].get("meta") or {} for i in head)):
        return order
    passages = [_Passage.read(str(rows[i].get("text") or "")[:1800]) for i in head]
    freq = Counter(word for row in passages for word in row.tokens)
    weights = {w: math.sqrt(math.log1p(len(head) / n)) * (0.4 if w in _BACKGROUND else 1.0)
               for w, n in freq.items()}
    columns = []
    for part, request in zip(parts, requests):
        scores = _scores(part, request, passages, weights)
        peak = max(scores)
        if peak < 2:
            return order
        columns.append([value / peak + 0.6 / (1 + 0.6 * rank) if value else 0
                        for rank, value in enumerate(scores)])

    front = [0]
    for scores in columns:
        leader = max(range(len(head)), key=scores.__getitem__)
        if leader not in front:
            front.append(leader)
    while len(front) < min(limit, len(head)):
        owned = Counter(max(range(len(parts)), key=lambda j: columns[j][i]) for i in front)
        value, rank = max((score / (1 + 0.35 * owned[j]), -i) for j, column in enumerate(columns)
                          for i, score in enumerate(column) if i not in front)
        if value <= 0:
            break
        front.append(-rank)
    return list(dict.fromkeys([*(head[i] for i in front), *order]))
