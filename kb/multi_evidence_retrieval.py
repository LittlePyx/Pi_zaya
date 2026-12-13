"""Diversify a bounded BM25 candidate window across explicit subquestions.

This is a permutation, not an additional retrieval channel. It cannot introduce
a paper, request a model or change the score attached to a piece of evidence.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

from kb.candidate_retriever import CandidateRetriever
from kb.product_query_policy import search_hits_with_fallback as _product_search
from kb.retrieval_query_terms import DIRECT_PROMPT_STOP_TOKENS
from kb.retrieval_source_scope import source_path_key
from kb.retrieval_terms import local_contextual_term_queries, local_term_queries
from kb.source_filters import is_temporary_source_path

_SPLIT = re.compile(
    r"[?？；;！。\n]+|(?<!\d)\.\s+(?=[A-Z])|"
    r"\s+(?:and|while|but|whereas)\s+(?=(?i:what|how|which|when|where|why|who|did|is|are|can|does)\b)"
    r"|，(?=[^。？！]{1,72}(?:什么|怎样|如何|多少|哪|是否))", re.I,
)
_STOP = DIRECT_PROMPT_STOP_TOKENS | {
    "was", "were", "being", "did", "they", "these", "those", "this", "them", "their", "then", "than",
    "use", "uses", "using", "used", "based", "compare", "comparison", "contrast", "between", "also", "both",
    "different", "each", "such", "through", "many", "much", "other", "during", "across", "far", "supply",
    "provide", "provides", "do", "away", "there", "under", "may", "its", "can", "been", "could", "result", "results",
}
# Small measurement vocabulary shared across subjects. These aliases are for
# matching within already retrieved passages, never part of a remote request.
_ROLES = (
    (r"多少|数值|取值|大小|多大|频率|温度|不确定度|尺寸|\b(?:how (?:many|much|far|fast|long)|rate|interval|fraction|accuracy|size|inferred|estimated|measured|value|magnitude)\b", "quantity"),
    (r"步数|步长|预热|训练", "step training"), (r"时间|时刻|日期", "time date"),
    (r"不确定|误差|精度", "uncertainty error accuracy"), (r"振幅|幅度", "amplitude"),
    (r"\bhow far\b|距离", "distance"), (r"偏差|偏置", "bias"), (r"频率|频段", "frequency"),
    (r"统计|方差|均值", "statistics variance mean"), (r"估计|估算", "estimate"),
    (r"学习率", "learning rate"), (r"消融", "ablation"), (r"实验|测试|评估", "experiment test evaluation"),
)
_MEASUREMENT = re.compile(
    r"(?:^|[^\w])\d+(?:\.\d+)?\s*(?:[%°±]|(?:[kKMGmunpμ]?(?:Hz|m|s|g|eV|W|V|Pa|J|pc|h)|dB|[hH]ours?|steps?|epochs?|years?)\b)"
    r"|[A-Za-zα-ω]\s*=\s*\d"
)
_RANGE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:to\b|[-–—]|至|到)\s*\d", re.I)
_MEASURE_TYPES = (
    ({"frequency", "频率", "频段"}, re.compile(r"\d\s*[mMkKGT]?Hz\b", re.I)),
    ({"length", "distance", "wavelength", "距离", "长度", "波长"}, re.compile(r"\d\s*(?:[a-zA-Zμµ]?m|[kMG]?pc|ly|AU)\b")),
    ({"duration", "elapsed", "latency", "用时", "时延"}, re.compile(r"\d\s*(?:[fpnμµum]?s|seconds?|minutes?|hours?)\b")),
    ({"temperature", "温度"}, re.compile(r"\d\s*(?:°[CF]|K|kelvin|摄氏度)\b")),
)
_EXPERIMENT_ID = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,9}\d{3,10}(?![A-Za-z0-9])")
_ESTIMATE = re.compile(r"\d\s*(?:±|\+/-)\s*\d")
_WORD = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]+")
_CJK_STOP = re.compile(r"什么|多少|分别|如何|为何|怎么|怎样|哪些|哪个|是否|为什么|什么样|[的与和及是为在了]")


def _words(text: str) -> list[str]:
    value = unicodedata.normalize("NFKC", text).casefold()
    out = []
    for token in _WORD.findall(value):
        if not token.isascii():
            for unit in _CJK_STOP.split(token):
                out.extend(unit[start:start + 2] for start in range(len(unit) - 1))
        elif token not in _STOP and (len(token) >= 2 or token.isdigit()):
            out.append(token[:-1] if len(token) >= 5 and token.endswith("s") and not token.endswith(("ss", "us", "is")) else token)
    return out


def _facets(query: str) -> list[tuple[list[str], bool]]:
    query = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0].strip()
    if len(query) > 1600 or not re.search(r"[?？；;]|(?:如何|多少|怎样|什么)|\b(?:how|what|which|where|why|compare|contrast)\b", query, re.I):
        return []
    parts = [part.strip() for part in _SPLIT.split(query) if part.strip()]
    if len(parts) < 2 or len(parts) > 6:
        return []
    result = []
    for part in parts:
        words = _words(part)
        if not words:
            continue
        roles = [tokens for pattern, tokens in _ROLES if re.search(pattern, part, re.I)]
        words.extend(w for role in roles if role != "quantity" for w in role.split())
        item = list(dict.fromkeys(words))[:18], "quantity" in roles
        if item not in result:
            result.append(item)
    return result if len(result) > 1 else []


def excerpt_relevance(query: str) -> Callable[[str], float] | None:
    """Reward an answer to one subquestion within the chosen sentence, never a nearby sentence."""
    facets = _facets(query)
    return _score_facets(facets) if facets else None


def _score_facets(facets: list[tuple[list[str], bool]]) -> Callable[[str], float]:
    questions = [
        (set(terms), set(zip(terms, terms[1:])), quantity,
         [pattern for kinds, pattern in _MEASURE_TYPES if kinds.intersection(terms)])
        for terms, quantity in facets
    ]

    def score(sentence: str) -> float:
        words = _words(sentence)
        pairs = set(zip(words, words[1:]))
        best = 0.0
        for terms, phrases, quantity, measures in questions:
            matched = terms.intersection(words)
            if not matched:
                continue
            value = len(matched) + len(phrases.intersection(pairs))
            if any(pattern.search(sentence) for pattern in measures):
                value += 3
            elif quantity and _MEASUREMENT.search(sentence):
                value += 2
            best = max(best, value)
        return best

    return score


@dataclass(frozen=True)
class _Excerpt:
    source: str
    quote: str
    terms: set[str]
    pairs: set[tuple[str, str]]
    score: float
    measured: bool


def complementary_excerpts(
    query: str, hits: list[dict], selected: list[tuple[int, dict]],
) -> list[tuple[int, dict]]:
    """Use a redundant same-paper slot for a stronger measured result, keeping its own citation number."""
    if not 1 < len(selected) < len(hits) <= 160:
        return selected
    facets = _facets(query)
    if not facets:
        return selected
    relevance = _score_facets(facets)
    wanted = {word for words, _ in facets for word in words}
    phrases = {p for words, _ in facets for p in zip(words, words[1:])}
    candidates = {}
    for index, hit in enumerate(hits, 1):
        meta = hit.get("meta") if isinstance(hit, dict) else None
        if not isinstance(meta, dict) or meta.get("local_phrase_match") or meta.get("citation_plan_evidence_quote"):
            continue
        if meta.get("evidence_ready") is False:
            continue
        source = source_path_key(meta.get("source_path"))
        quote = " ".join(str(meta.get("local_evidence_excerpt") or "").split())
        if not source or not quote or len(quote) > 340 or quote not in " ".join(str(hit.get("text") or "")[:32_000].split()):
            continue
        words = _words(quote)
        candidates[index] = _Excerpt(
            source, quote, wanted.intersection(words), phrases.intersection(zip(words, words[1:])),
            relevance(quote), any(pattern.search(quote) for pattern in (_MEASUREMENT, _RANGE, _ESTIMATE)),
        )

    # Preserve the lead and work backwards. Other papers can't make a term
    # redundant. A date, plain count, inequality or decimal is worth keeping
    # even when the quantity lacks a recognized unit.
    result = selected.copy()
    for position in range(len(result) - 1, 0, -1):
        index = result[position][0]
        current = candidates.get(index)
        if not current or not current.terms or current.measured or re.search(r"(?<![\w,])\d+\b", current.quote):
            continue
        shown = {i for i, _ in result}
        peers = [p for i, p in candidates.items() if i in shown and i != index and p.source == current.source]
        if not current.terms.issubset(word for p in peers for word in p.terms):
            continue
        if not current.pairs.issubset(pair for p in peers for pair in p.pairs):
            continue
        used = {p.quote for p in peers} | {current.quote}
        options = (i for i, p in candidates.items() if i not in shown and p.source == current.source
                   and p.measured and p.score > current.score and p.quote not in used)
        replacement = max(options, key=lambda i: candidates[i].score, default=None)
        if replacement is not None:
            result[position] = (replacement, hits[replacement - 1])
    return result


def _abbreviations(facets: list[tuple[list[str], bool]], bodies: list[str]) -> None:
    """Use initials only if this candidate pool actually defines the acronym."""
    for terms, _ in facets:
        for start in range(len(terms) - 2):
            for size in (3, 4, 5):
                span = terms[start:start + size]
                if len(span) != size or not all(word.isascii() and word.isalpha() for word in span):
                    continue
                code = "".join(word[0] for word in span).upper()
                if not any(f"({code})" in text for text in bodies):
                    continue
                pattern = re.compile(r"\b" + r"[\s-]+".join(re.escape(t) + "s?" for t in span)
                                     + r"\s*\(" + code + r"\)", re.I)
                if any(pattern.search(text) for text in bodies) and code.casefold() not in terms:
                    terms.append(code.casefold())
                    break


def diversify_evidence(query: str, hits: list[dict], *, top_k: int) -> list[int]:
    """Return source-preserving indices. Unmatched questions keep the original order."""
    order = list(range(len(hits)))
    if len(hits) < 3 or top_k < 2:
        return order
    facets = _facets(query)
    if not facets:
        return order
    bodies = [str(h.get("text") or "")[:6000] for h in hits[:160]]
    _abbreviations(facets, bodies)
    terms = set().union(*(words for words, _ in facets))
    documents = []
    frequencies: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    # A single explicit experiment ID is a soft document prior. It is not a
    # restriction and is disabled for comparisons naming multiple IDs.
    labels = set(_EXPERIMENT_ID.findall(query))
    identifier = next(iter(labels)).casefold() if len(labels) == 1 else ""
    anchored = set()
    for rank, hit in enumerate(hits[:160]):
        meta = hit.get("meta") or {}
        if meta.get("evidence_ready") is False:
            continue
        key = source_path_key(meta.get("source_path") or meta.get("source_name"))
        body = bodies[rank]
        words = _words(body)
        overlap = set(words) & terms
        if not key or not overlap:
            continue
        if identifier and identifier in overlap:
            anchored.add(key)
        frequencies.update(overlap)
        pairs = {(a, b) for a, b in zip(words, words[1:]) if a in terms and b in terms}
        sources[key] += 1 / (rank + 2)
        # Large merged blocks and reference lists often contain the same
        # words in unrelated records. Prefer locally coherent evidence.
        density = min(1.0, math.sqrt(1600 / max(1, len(body))))
        if len(re.findall(r"\b(?:19|20)\d\d\b", body)) >= 6 or len(re.findall(r"\[\d+\]", body)) >= 10:
            density *= 0.6
        documents.append((rank, key, overlap, pairs, bool(_MEASUREMENT.search(body)), density, words))
    if not documents:
        return order
    weights = {word: 1 + math.log((1 + len(documents)) / (1 + freq)) for word, freq in frequencies.items()}
    rankings = []
    for words, quantity in facets:
        candidates = []
        measures = [pattern for kinds, pattern in _MEASURE_TYPES if kinds.intersection(words)]
        wants_range = bool(set(words) & {"interval", "range", "范围", "区间", "跨度"})
        wants_error = bool(set(words) & {"inferred", "estimated", "estimate", "uncertainty", "error", "测量", "精度"})
        for rank, key, overlap, pairs, has_number, density, body_words in documents:
            matched = overlap.intersection(words)
            if not matched:
                continue
            score = sum(weights[word] for word in sorted(matched))
            if len(matched) >= 2:
                previous = {}
                close = set()
                for pos, word in enumerate(body_words):
                    if word not in matched:
                        continue
                    if any(0 < pos - last <= 14 and term != word for term, last in previous.items()):
                        close.add(word)
                    previous[word] = pos
                score += 0.8 * len(close)
            for word in matched:
                if len(word) >= 3 and word.isascii() and word.upper() in bodies[rank] and not word.isdigit() and body_words.count(word) > 1:
                    score += 1.5
            score += 2 * sum((a, b) in pairs for a, b in zip(words, words[1:]))
            score *= density * (1 + 0.3 * min(1, sources[key]) + 0.35 / (1 + rank / 4))
            if anchored and key not in anchored:
                score *= 0.55
            if measures and any(pattern.search(bodies[rank]) for pattern in measures):
                score *= 1.65
            if quantity and has_number:
                score *= 1.4
                if wants_range and _RANGE.search(bodies[rank]):
                    score *= 1.45
                if wants_error and _ESTIMATE.search(bodies[rank]):
                    score *= 1.5
            candidates.append((-score, rank))
        if candidates:
            rankings.append([rank for _, rank in sorted(candidates)])
    if len(rankings) < 2:
        return order
    # Preserve the top answer to the original question. One slot per aspect
    # before a second round prevents a frequent subtopic from monopolizing K.
    selected = [0]
    for level in range(2):
        for ranking in rankings:
            for rank in ranking[:level + 1]:
                if rank not in selected and len(selected) < top_k:
                    selected.append(rank)
    return selected + [rank for rank in order if rank not in selected]


def split_subquestions(query: str, *, max_parts: int = 4) -> list[str]:
    """Extract independent subquestion clauses for local candidate fan-out."""
    clean = re.split(r"(?im)^QUERY SCOPE:", str(query or ""), maxsplit=1)[0].strip()
    if len(clean) > 1600 or not _facets(clean):
        return []
    raw_parts = [part.strip(" \t\r\n?？；;。！!，,") for part in _SPLIT.split(clean) if part.strip()]
    out: list[str] = []
    seen: set[str] = set()
    for part in raw_parts:
        words = _words(part)
        if len(words) < 2:
            continue
        key = " ".join(words)
        if key in seen or part.casefold() == clean.casefold():
            continue
        seen.add(key)
        out.append(part)
        if len(out) >= max_parts:
            break
    return out if len(out) >= 2 else []


def _hit_dedup_key(hit: dict) -> tuple[str, str, str]:
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    src = source_path_key(meta.get("source_path") or hit.get("source_path") or meta.get("source_name") or "")
    cid = str(meta.get("chunk_id") or hit.get("id") or "").strip()
    body = " ".join(str(hit.get("text") or "").split())[:240]
    return (src, cid, body)


def _fanout_subquestion_hits(
    prompt_text: str,
    retriever: CandidateRetriever,
    hits: list[dict],
    scores: list[float],
    *,
    top_k: int,
    settings: Any,
) -> tuple[list[dict], list[float]]:
    subquestions = split_subquestions(prompt_text)
    if not subquestions:
        return hits, scores
    db_dir = getattr(settings, "db_dir", None) if settings is not None else None
    seen = {_hit_dedup_key(h) for h in hits if isinstance(h, dict)}
    out_hits = list(hits)
    out_scores = list(scores)
    per_sub_k = max(6, min(16, int(top_k or 4) * 2))
    for sub_q in subquestions:
        probes = [sub_q]
        if db_dir:
            for alias_q in [*local_contextual_term_queries(db_dir, sub_q), *local_term_queries(db_dir, sub_q)][:2]:
                if alias_q and alias_q not in probes:
                    probes.append(alias_q)
        for probe in probes:
            try:
                sub_hits = retriever.search(probe, top_k=per_sub_k) or []
            except Exception:
                continue
            for item in sub_hits:
                if not isinstance(item, dict):
                    continue
                meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
                src_raw = str(meta.get("source_path") or item.get("source_path") or "")
                if meta.get("evidence_ready") is False or (src_raw and is_temporary_source_path(src_raw)):
                    continue
                key = _hit_dedup_key(item)
                if key in seen:
                    continue
                seen.add(key)
                out_hits.append(item)
                out_scores.append(float(item.get("score", 0.0) or 0.0))
    return out_hits, out_scores


def search_hits_with_fallback(
    prompt_text: str, retriever: CandidateRetriever, top_k: int, settings: Any, **options: Any,
) -> tuple[list[dict], list[float], str, bool, list[str]]:
    hits, scores, query, translated, variants = _product_search(prompt_text, retriever, top_k, settings, **options)
    if len(scores) != len(hits):
        return hits, scores, query, translated, variants
    hits, scores = _fanout_subquestion_hits(
        prompt_text, retriever, hits, scores, top_k=top_k, settings=settings,
    )
    order = diversify_evidence(prompt_text, hits, top_k=top_k)
    return [hits[i] for i in order], [scores[i] for i in order], query, translated, variants
