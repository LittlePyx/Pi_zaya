"""Recover a unique direct sentence for an entire Chinese question in an admitted chunk."""
from __future__ import annotations

import re
from dataclasses import dataclass

from kb.chinese_answer_slots import _REASON, _SKIP, answer_slots
from kb.chinese_method_evidence import _DECLARE, method_targets
from kb.evidence_excerpt_cues import bibliography_fragment, excerpt_cues, fixed_selection, ranking_body
from kb.evidence_questions import QuestionPart, _roles, _words, complete_questions, concepts, settings
from kb.excerpt_boundaries import (
    BLOCK_BOUNDARY, ELLIPSIS, MAX_PREVIEW, SENTENCE_SPLIT, displayed_excerpt, single_page,
)

from .excerpt_context import detached_cells, prose_ranges, title_or_ticks


_COMPARISON = re.compile(r"\b(?:more|less|better|worse|higher|lower)\b.{0,96}\bthan\b|\boutperform\w*\b", re.I)
_PATCH_SIZE = re.compile(r"\bcrop(?:ped)?\s+\d+\s+patches\s+(?:of\s+|with\s+)?(?:size\s+)?\d+\s*[×x]\s*\d+\b", re.I)
_SYMBOL = re.compile(r"[Α-Ωα-ω]")


@dataclass(frozen=True)
class _Request:
    names: tuple[re.Pattern, ...]
    roles: frozenset[str]
    phases: frozenset[str]
    relation: str

    def matches(self, words: set[str], sentence: str) -> bool:
        if any(not name.search(sentence) for name in self.names):
            return False
        if self.phases - settings(sentence.replace("baselines", "baseline")):
            return False
        common = self.roles & words
        if self.relation == "dimensions":
            return bool(_PATCH_SIZE.search(sentence))
        if self.relation == "comparison":
            return len(self.names) + len(common) >= 3 and bool(_COMPARISON.search(sentence))
        if not (_DECLARE.search(sentence) or re.search(r"\bwe (?:search|select|compute|estimate|apply|define)\b", sentence, re.I)):
            return False
        if self.relation == "reason":
            return bool(common and _REASON.search(sentence))
        return bool(common or self.relation == "symbol")


def _request(part: QuestionPart) -> _Request | None:
    # Keep symbols case-sensitive. A requested model and a variable must
    # occur in the same sentence, even if both appear in the same chunk.
    text = part.text
    symbols = set(_SYMBOL.findall(text))
    names = tuple(re.compile(r"(?<![\w-])" + re.escape(n) + r"(?![\w-])", 0 if n in symbols else re.I)
                  for n in sorted(set(part.names) | symbols))
    roles = frozenset(concepts(_roles(text)[0])) - {"train", "test", "model", "data", "dataset"}
    if names and re.search(r"为什么|为何|原因", text):
        relation = "reason"
    elif {"crop", "patch"} <= roles and "多少" in text and re.search(r"多大|尺寸|大小", text):
        relation = "dimensions"
    elif re.search(r"优于|更准确|相比|相较", text):
        relation = "comparison"
    elif len(names) >= 2 and re.search(r"如何|怎样|选取|设计|采用", text):
        relation = "symbol" if symbols else "action"
    else:
        return None
    # A direction is not a measured operating condition.
    return _Request(names, roles, settings(text.replace("运行方向", "")), relation)


def question_previews(query: str, hits: list[dict]) -> list[dict]:
    """Only change the excerpt, never the underlying source, rank or confidence."""
    parts = list(complete_questions(query))
    if not parts or re.search(r"原文|引用编号|参考文献", query) or any(fixed_selection(h) for h in hits):
        return hits
    requests = [r for p in parts if (r := _request(p))]
    if not requests or len({(h.get("meta") or {}).get("source_path") for h in hits}) != 1:
        return hits
    choices = [set() for _ in requests]
    previews = {}
    for i, hit in enumerate(hits):
        meta = hit.get("meta") or {}
        text = ranking_body(hit, query)
        raw = meta.get("local_evidence_excerpt")
        if (not raw or raw not in text or not single_page(meta) or not meta.get("source_path")
                or not meta.get("chunk_id") or not isinstance(hit.get("score"), (float, int)) or hit["score"] <= 0):
            continue
        previews[i] = displayed_excerpt(raw, meta) or raw
        for a, b in prose_ranges(text):
            sentence = text[a:b].strip()
            if (not 30 <= len(sentence) <= MAX_PREVIEW or not sentence.endswith(".")
                    or not re.match("[A-Z]", sentence) or BLOCK_BOUNDARY.search(sentence)
                    or _SKIP.search(sentence) or re.search(r"\b(?:if|may|might|could|previous|prior)\b", sentence, re.I)
                    or bibliography_fragment(sentence) or detached_cells(sentence) or title_or_ticks(sentence)):
                continue
            words = set(concepts(_words(sentence)))
            for j, request in enumerate(requests):
                if request.matches(words, sentence):
                    choices[j].add((i, sentence))
    unique = [next(iter(c)) for c in choices if len(c) == 1]
    if not unique:
        return hits
    targets = (*answer_slots(query), *method_targets(query))
    result = hits.copy()
    for i, sentence in unique:
        shown = previews[i]
        if any(sentence in quote for quote in previews.values()) or sum(k == i for k, _ in unique) > 1:
            continue
        if re.search(r"\b(?:might not|may not|cannot|never|except|unless)\b", shown, re.I):
            continue
        if any(t.score(s.strip()) for s in SENTENCE_SPLIT.split(shown.replace(ELLIPSIS, "\n\n")) for t in targets):
            continue
        if any(old.value and not new.value for old, new in zip(excerpt_cues(parts, shown), excerpt_cues(parts, sentence))):
            continue
        meta = dict(hits[i]["meta"])
        for key in ("local_excerpt_joined", "local_excerpt_gaps", "excerpt_left_clipped", "excerpt_right_clipped"):
            meta.pop(key, None)
        meta["local_evidence_excerpt"] = sentence
        result[i] = {**hits[i], "meta": meta}
    return result
