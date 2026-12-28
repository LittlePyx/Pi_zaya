"""Recover a unique direct sentence for an entire Chinese question in an admitted chunk."""
from __future__ import annotations

import re
from dataclasses import dataclass

from kb.chinese_answer_slots import _REASON, _SKIP, answer_slots
from kb.chinese_method_evidence import _DECLARE, method_targets
from kb.evidence_excerpt_cues import (
    _NUMERIC, _REFERENCE, bibliography_fragment, excerpt_cues, fixed_selection, ranking_body,
)
from kb.evidence_method_statements import asks_direction_roles, states_direction_roles
from kb.evidence_questions import QuestionPart, _roles, _words, complete_questions, concepts, mentions_name, settings
from kb.excerpt_boundaries import (
    BLOCK_BOUNDARY, ELLIPSIS, MAX_PREVIEW, SENTENCE_SPLIT, displayed_excerpt, single_page,
)

from .excerpt_context import detached_cells, prose_ranges, title_or_ticks
from .question_context import extend, needs_context, possible_context


_COMPARISON = re.compile(r"\b(?:more|less|better|worse|higher|lower)\b.{0,96}\bthan\b|\boutperform\w*\b", re.I)
_PATCH_SIZE = re.compile(r"\bcrop(?:ped)?\s+\d+\s+patches\s+(?:of\s+|with\s+)?(?:size\s+)?\d+\s*[×x]\s*\d+\b", re.I)
_SYMBOL = re.compile(r"[Α-Ωα-ω]")
_OUTPUT_GRID = re.compile(
    r"\b(?:synthesi[sz]\w*|generat\w*|resiz\w*|(?:up|down)[- ]?sampl\w*)\b"
    r"[^.;:]{0,100}\b(?:at|to|of)\s+(\d+\s*[×x]\s*\d+)\s+(?:resolution|pixels)\b", re.I,
)
_INPUT_SIZE = re.compile(r"\b(?:input|source|raw|original)\b[^,;:.]{0,48}\d+\s*[×x]\s*\d+", re.I)
_NOT_LISTED = re.compile(
    r"\b(?:unavailable|unknown|missing|omitted|undefined|absent|not|see|sections?|appendix|tables?|figures?)\b", re.I,
)
_METRICS = re.compile(r"\b(?:compare|report|use|evaluate)\s+(two|three|four|five)\s+metrics\b[^.]*:", re.I)
_COUNTS = dict(zip("二两三四五", ("two", "two", "three", "four", "five")))


@dataclass(frozen=True)
class _Request:
    names: tuple[re.Pattern, ...]
    roles: frozenset[str]
    phases: frozenset[str]
    relation: str
    count: str = ""

    def matches(self, words: set[str], sentence: str) -> bool:
        if any(not name.search(sentence) for name in self.names):
            return False
        if self.phases - settings(sentence.replace("baselines", "baseline")):
            return False
        common = self.roles & words
        if self.relation == "roles":
            return len(common) >= 2 and states_direction_roles(sentence)
        if self.relation == "output":
            return ("resolution" in common and len(common) >= 3 and bool(_OUTPUT_GRID.search(sentence))
                    and not _INPUT_SIZE.search(sentence))
        if self.relation == "metrics":
            match = _METRICS.search(sentence)
            return bool(len(common) >= 3 and match and match[1].lower() == self.count
                        and not _NOT_LISTED.search(sentence)
                        and re.search(r"\b[A-Za-z][^:]*\band\s+[A-Za-z]", sentence[match.end():]))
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
    count = ""
    if names and re.search(r"为什么|为何|原因", text):
        relation = "reason"
    elif {"crop", "patch"} <= roles and "多少" in text and re.search(r"多大|尺寸|大小", text):
        relation = "dimensions"
    elif re.search(r"优于|更准确|相比|相较", text):
        relation = "comparison"
    elif len(names) >= 2 and re.search(r"如何|怎样|选取|设计|采用", text):
        relation = "symbol" if symbols else "action"
    elif re.search(r"\d", text):
        return None
    elif asks_direction_roles(text):
        relation = "roles"
    elif "resolution" in roles and re.search(r"合成|生成|采样|缩放", text) and "多少" in text:
        relation = "output"
    elif match := re.search(r"哪([二两三四五])[个种项]指标", text):
        relation, count = "metrics", _COUNTS[match[1]]
    else:
        return None
    # A direction is not a measured operating condition.
    return _Request(names, roles, settings(text.replace("运行方向", "")), relation, count)


def _bind(text: str, sentences: set[str], meta: dict) -> str:
    """Bind two answers in source order, eliding at most one short section heading."""
    if len(sentences) == 1:
        meta["local_evidence_excerpt"] = next(iter(sentences))
        return meta["local_evidence_excerpt"]
    if len(sentences) != 2 or any(text.count(s) != 1 for s in sentences):
        return ""
    first, last = sorted(sentences, key=text.index)
    start, end = text.index(first), text.index(last) + len(last)
    raw = text[start:end]
    gap = raw[len(first):-len(last)]
    if not gap or not (gap.isspace() or re.fullmatch(r"\s+Evaluation (?:Measures|Metrics)\.\s+", gap)):
        return ""
    meta.update(local_evidence_excerpt=raw, local_excerpt_joined=True)
    if gap.strip():
        meta["local_excerpt_gaps"] = [[len(first), len(raw) - len(last)]]
    return displayed_excerpt(raw, meta)


def question_previews(query: str, hits: list[dict]) -> list[dict]:
    """Only change the excerpt, never the underlying source, rank or confidence."""
    parts = list(complete_questions(query))
    if not parts or re.search(r"原文|引用编号|参考文献", query) or any(fixed_selection(h) for h in hits):
        return hits
    requests = [r for p in parts if (r := _request(p))]
    extra = needs_context(query)
    if (not requests and not extra) or len({(h.get("meta") or {}).get("source_path") for h in hits}) != 1:
        return hits
    choices = [set() for _ in requests]
    previews = {}
    candidates = {}
    for i, hit in enumerate(hits):
        meta = hit.get("meta") or {}
        text = ranking_body(hit, query)
        raw = meta.get("local_evidence_excerpt")
        if (not raw or raw not in text or not single_page(meta) or not meta.get("source_path")
                or not meta.get("chunk_id") or not isinstance(hit.get("score"), (float, int)) or hit["score"] <= 0):
            continue
        previews[i] = displayed_excerpt(raw, meta) or raw
        candidates[i] = []
        for a, b in prose_ranges(text):
            sentence = text[a:b].strip()
            if (not 30 <= len(sentence) <= MAX_PREVIEW or not sentence.endswith(".")
                    or not re.match("[A-Z]", sentence) or BLOCK_BOUNDARY.search(sentence)
                    or _SKIP.search(sentence) or re.search(r"\b(?:if|may|might|could|previous|prior)\b", sentence, re.I)
                    or bibliography_fragment(sentence) or detached_cells(sentence) or title_or_ticks(sentence)):
                continue
            if extra and possible_context(sentence):
                candidates[i].append(sentence)
            if not requests:
                continue
            words = set(concepts(_words(sentence)))
            for j, request in enumerate(requests):
                if request.matches(words, sentence):
                    choices[j].add((i, sentence))
    unique: dict[int, set[str]] = {}
    protected = set()
    for request, matches in zip(requests, choices):
        if len(matches) == 1:
            i, sentence = next(iter(matches))
            unique.setdefault(i, set()).add(sentence)
            if request.relation in {"roles", "output", "metrics"}:
                protected.add(i)
    targets = (*answer_slots(query), *method_targets(query)) if unique else ()
    result = hits.copy()
    for i, sentences in unique.items():
        shown = previews[i]
        if any(s in quote for s in sentences for quote in previews.values()):
            continue
        if re.search(r"\b(?:might not|may not|cannot|never|except|unless)\b", shown, re.I):
            continue
        # Translated cues are weaker than an explicit name or symbol.
        if i in protected or len(sentences) > 1:
            if _SKIP.search(shown) or (_NUMERIC.search(_REFERENCE.sub("", shown))
                                       and any(mentions_name(p, shown) for p in parts)):
                continue
        if any(t.score(s.strip()) for s in SENTENCE_SPLIT.split(shown.replace(ELLIPSIS, "\n\n")) for t in targets):
            continue
        meta = dict(hits[i]["meta"])
        for key in ("local_excerpt_joined", "local_excerpt_gaps", "excerpt_left_clipped", "excerpt_right_clipped"):
            meta.pop(key, None)
        visible = _bind(ranking_body(hits[i], query), sentences, meta)
        if not visible or any(old.value and not new.value for old, new in zip(
            excerpt_cues(parts, shown), excerpt_cues(parts, visible),
        )):
            continue
        result[i] = {**hits[i], "meta": meta}
    for i, sentences in candidates.items():
        if i in unique or not sentences:
            continue
        unseen = [s for s in sentences if not any(s in v for v in previews.values())]
        if unseen and (meta := extend(parts, ranking_body(hits[i], query), unseen, hits[i]["meta"])):
            result[i] = {**hits[i], "meta": meta}
    return result
