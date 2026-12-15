"""Bounded follow-up inside papers already returned by the active local BM25 index."""
from __future__ import annotations

import copy
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath

from kb.evidence_questions import QuestionPart, _FORMS, _words, concepts
from kb.product_query_policy import candidate_identity
from kb.retrieval_source_scope import source_path_key
from kb.source_filters import is_temporary_source_path
from kb.tokenize import tokenize

_MAX_PER_SOURCE = 256
_TITLE_FIELDS = ("title", "paper_title", "doc_title", "source_title")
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
    tokens: tuple[str, ...]


def _opening(path: str, rows: list[dict]) -> Opening:
    """Metadata or the beginning of a paper supplies a hint, never quoted evidence."""
    meta = rows[0]["meta"]
    leading = " ".join(str(row.get("text") or "")[:1800] for row in rows[:3]
                       if str(row["meta"].get("page_start") or "1") in {"1", "2"})[:3400]
    title = " ".join([PurePosixPath(path).stem, *(str(meta.get(k) or "")[:240] for k in _TITLE_FIELDS),
                      leading.partition("\n")[0][:160]])
    defined = {clause.casefold() for clause in _CLAIM.findall(leading)}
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
    return Opening(frozenset(_words(title)), frozenset(tokens), frozenset(defined), tokens)


def _spelled_out(name: str, opening: Opening) -> bool:
    # Camel-case abbreviation and a nearby expansion in the title/abstract.
    stems = re.findall(r"[A-Z][a-z]{2,}", name)
    if len(stems) != 2:
        return False
    a, b = (s.casefold() for s in stems)
    return any(word.startswith(a) and any(t.startswith(b) for t in opening.tokens[i+1:i+6])
               for i, word in enumerate(opening.tokens))


def _source_scores(parts: list[QuestionPart], heads: dict[str, Opening]) -> list[dict[str, float]]:
    display = {m[0].casefold(): m[0] for part in parts for m in _NAME.finditer(part.text)}
    out = []
    for part in parts:
        labels = [w for name in (part.names or part.context) for w in _words(name) if len(w) >= 3]
        phrase = set(zip(part.direct, part.direct[1:]))
        weights = {}
        for path, head in heads.items():
            weight = 0
            for name in dict.fromkeys(labels):
                if name in head.defined or _spelled_out(display.get(name, ""), head):
                    weight += 6
                elif name in head.title:
                    weight += 3
                elif name in head.introduction:
                    weight += 1
            # Longer matches outrank an isolated subject in a related-work discussion.
            if len(labels) > 1 and " ".join(labels) in head.defined:
                weight += 8
            first = concepts(list(head.tokens[:28]))
            weight += 2 * min(2, len(phrase.intersection(zip(first, first[1:]))))
            genre = part.keywords & {"review", "tutorial", "survey", "handbook", "manual", "guideline"}
            if genre and phrase.intersection(zip(first, first[1:])):
                weight = weight + 5 if genre & head.title else min(1, weight)
            weights[path] = weight
        out.append(weights)
    # A leading clause such as "in the ... paper, ..." supplies a soft
    # source prior for the following ellipsis. A comparison or a different
    # subject ends it. Never infer this from an incidental term in the body.
    if (parts and out[0] and re.search(r"\b(?:paper|article|study)\b|论文|文中", parts[0].text, re.I)
            and (peak := max(out[0].values())) >= 2 and list(out[0].values()).count(peak) == 1):
        source = max(out[0], key=out[0].get)
        for part, hints in zip(parts[1:], out[1:]):
            if (part.names or any(hints.values())
                    or re.search(r"\b(?:other|different|contrast|compare)\b|另一|对比|比较", part.text, re.I)):
                break
            hints[source] = min(6, peak + 2)
    return out


def _local_terms(part: QuestionPart) -> set[str]:
    terms = set(part.keywords) | set(part.terms)
    for group in _FORMS:
        if group[0] in part.keywords:
            terms.update(group)
    terms.update(w + "s" for w in list(terms) if len(w) >= 4 and w.isascii() and w.isalpha())
    return {word for word in tokenize(" ".join(sorted(terms))) if not word.isdecimal()}


def _missing(part: QuestionPart, previews: list[set[str]]) -> bool:
    wanted = set(part.direct) - set(part.names)
    if len(wanted) < 2 or part.conditions or part.numeric:
        return True
    return not any(len(wanted & group) >= max(2, 0.75 * len(wanted)) for group in previews)


class PaperPostings:
    """Per-index, read-only row positions. No query, glossary or cross-library cache."""

    def __init__(self, rows: list[dict]):
        grouped: dict[str, list[int]] = {}
        for i, row in enumerate(rows):
            meta = row.get("meta") or {}
            key = source_path_key(meta.get("source_path"))
            if not key or meta.get("evidence_ready") is False:
                continue
            grouped.setdefault(key, []).append(i)
        self.rows = {k: tuple(indices) for k, indices in grouped.items() if not is_temporary_source_path(k)}
        self.openings = {k: _opening(k, [rows[i] for i in indices[:3]]) for k, indices in self.rows.items()}
        self.by_name: dict[str, list[str]] = {}
        for key, head in self.openings.items():
            for token in head.defined | head.title | {t[:3] for t in head.introduction if len(t) > 3}:
                self.by_name.setdefault(token, []).append(key)
            for i, first in enumerate(head.tokens):
                if len(first) >= 4 and first in head.title:
                    for last in head.tokens[i+1:i+6]:
                        if len(last) >= 4:
                            self.by_name.setdefault(first[:3] + "-" + last[:3], []).append(key)

    def expand(
        self, parts: list[QuestionPart], hits: list[dict], order: list[int], top_k: int, *,
        chunks: list[dict], frequencies: list[dict], idf: dict[str, float],
    ) -> tuple[list[dict], list[dict[str, float]]]:
        paths = list(dict.fromkeys(candidate_identity(h)[0] for h in hits[:160]))
        heads = {k: self.openings[k] for k in paths[:24] if k in self.openings}
        for part in parts:
            for name in _NAME.findall(part.text):
                stems = re.findall(r"[A-Z][a-z]{2,}", name)
                if len(stems) == 2:
                    code = "-".join(w[:3].casefold() for w in stems)
                    for k in self.by_name.get(code, [])[:6]:
                        heads.setdefault(k, self.openings[k])
            for name in part.names[:4]:
                for token in (name, name[:3]):
                    sources = self.by_name.get(token, [])
                    if len(sources) <= 6:
                        heads.update((k, self.openings[k]) for k in sources if len(heads) < 36)
        weights = _source_scores(parts, heads)
        if not heads or len(hits) >= 160:
            return [], weights
        previews = [set(concepts(_words(str(hits[i].get("text") or "")[:1400]))) for i in order[:top_k]]
        seen = {candidate_identity(h) for h in hits}
        counts = Counter(candidate_identity(hits[i])[0] for i in order[:top_k])
        batches = []
        budget = min(160 - len(hits), 3 * top_k, 36)
        for part, hints in zip(parts, weights):
            if not _missing(part, previews):
                continue
            terms = sorted(w for w in _local_terms(part) if w in idf and w not in part.names)
            if not terms:
                continue
            # Limit work even for very long books. Use the corpus IDF and
            # document frequencies already held by this retriever.
            relevant = [k for k in heads if k in counts or k in paths or hints[k] >= 6]
            papers = sorted(relevant, key=lambda k: (-hints[k], -counts[k]))[:3]
            width = min(12, top_k + 2 * int(bool(part.conditions or part.numeric)))
            batch = []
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
                        positives.append((-value, i))
                for _, i in sorted(positives)[:width]:
                    batch.append(i)
            batches.append(batch)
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
