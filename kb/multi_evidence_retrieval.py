"""Diversify local candidates and fill missing subquestions through the same scoped retriever."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from kb.candidate_retriever import CandidateRetriever
from kb.evidence_rank_slots import balance_leaders, coordinated_topics, first_subject_passage, paired_setting_slot
from kb.excerpt_boundaries import (
    ELLIPSIS, EXPLICIT_IDENTIFIER, MAX_PREVIEW, SENTENCE_SPLIT, displayed_excerpt, numbered_labels,
    statement_sources, statement_start,
)
from kb.product_query_policy import candidate_identity, merge_expanded_results, search_hits_with_fallback as _product_search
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
# Small local vocabulary for measurements and experimental settings.
# These aliases never enter a translation or generation prompt.
_ROLES = (
    (r"多少|数值|取值|大小|多大|多久|多远|频率|温度|不确定度|尺寸|评估结果|得分|\b(?:how (?:many|much|far|fast|long)|rate|interval|fraction|accuracy|size|inferred|estimated|measured|value|magnitude|error|delay|width|duration|distance)\b", "quantity"),
    (r"步数|步长|迭代步", "step"), (r"预热", "warmup"), (r"预训练", "pretraining"), (r"训练", "training"),
    (r"时间|时刻|日期", "time date"), (r"时长|多久|用时", "duration time"), (r"延迟|时延", "delay latency"),
    (r"不确定|误差|精度", "uncertainty error accuracy"), (r"振幅|幅度", "amplitude"),
    (r"\bhow far\b|距离|多远", "distance"), (r"偏差|偏置", "bias"), (r"频率|频段", "frequency"),
    (r"测量|测得", "measurement"), (r"波长", "wavelength"), (r"光源", "light source"),
    (r"图案", "pattern"), (r"互补", "complementary"), (r"调制", "modulation"), (r"采样", "sampling"),
    (r"投影", "projection"), (r"重建", "reconstruction"), (r"帧率", "frame rate"),
    (r"分辨率", "resolution"), (r"微镜阵列|微镜器件", "digital micromirror device dmd"),
    (r"位置", "position"), (r"向量", "vector"), (r"卷积", "convolution"), (r"噪声", "noise"),
    (r"批量|批次", "batch size"), (r"权重", "weight"), (r"衰减", "decay"), (r"动量", "momentum"),
    (r"迭代", "iteration"), (r"初始化", "initialization"), (r"优化器", "optimizer"), (r"默认", "default"),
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
    ({"duration", "elapsed", "latency", "delay", "用时", "时延"}, re.compile(r"\d\s*(?:[fpnμµum]?s|seconds?|minutes?|hours?)\b")),
    ({"accuracy", "error", "fraction", "percent", "percentage"}, re.compile(r"\d\s*%")),
    ({"repetition", "modulation"}, re.compile(r"\d\s*[mMkKGT]?Hz\b", re.I)),
    ({"temperature", "温度"}, re.compile(r"\d\s*(?:°[CF]|K|kelvin|摄氏度)\b")),
)
_EXPERIMENT_ID = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,9}\d{3,10}(?![A-Za-z0-9])")
_ESTIMATE = re.compile(r"\d\s*(?:±|\+/-)\s*\d")
_WORD = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]+")
_CJK_STOP = re.compile(r"什么|多少|分别|如何|为何|怎么|怎样|哪些|哪个|是否|为什么|什么样|[的与和及是为在了]")
_INSTRUCTION = re.compile(
    r"^(?:请(?:核对|注意|区分|勿)|不要|不能用|若无|如果没有|"
    r"(?:do not|don't|keep the|avoid|use only|if (?:not|missing)|cite the|give (?:the )?sources?)\b)", re.I,
)


def _parts(query: str) -> list[str]:
    parts = [part.strip() for part in _SPLIT.split(query) if part.strip()]
    return [p for i, p in enumerate(parts) if not i or not _INSTRUCTION.match(p)]


def _words(text: str) -> list[str]:
    value = unicodedata.normalize("NFKC", text).casefold()
    value = re.sub(r"\b(?:pre[ -]train(?:ing)?|warm[ -]up|fine[ -]tun(?:ing|e))\b",
                   lambda m: m[0].replace(" ", "").replace("-", ""), value)
    out = []
    for token in _WORD.findall(value):
        if not token.isascii():
            for unit in _CJK_STOP.split(token):
                out.extend(unit[start:start + 2] for start in range(len(unit) - 1))
        elif token not in _STOP and (len(token) >= 2 or token.isdigit()):
            out.append(token[:-1] if len(token) >= 5 and token.endswith("s") and not token.endswith(("ss", "us", "is")) else token)
    return out


def _roles(part: str) -> tuple[list[str], bool]:
    roles = [tokens for pattern, tokens in _ROLES if re.search(pattern, part, re.I)]
    return [w for role in roles if role != "quantity" for w in role.split()], "quantity" in roles


def _facets(query: str) -> list[tuple[list[str], bool]]:
    query = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0].strip()
    if len(query) > 1600 or not re.search(r"[?？；;]|(?:如何|多少|怎样|什么)|\b(?:how|what|which|where|why|compare|contrast)\b", query, re.I):
        return []
    parts = _parts(query)
    if len(parts) < 2 or len(parts) > 6:
        return []
    result = []
    for part in parts:
        words = _words(part)
        if not words:
            continue
        labels, quantity = _roles(part)
        item = list(dict.fromkeys([*words, *labels]))[:26], quantity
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
    facets: tuple[float, ...]
    whole: bool
    specific: bool
    diagram: bool
    identifiers: frozenset[str]


def _diagram_labels(text: str) -> bool:
    """PDF text layers can turn an illustration into dozens of single-line labels."""
    if not re.search(r"\b(?:fig(?:ure)?\.?)\s*\d|图\s*\d", text, re.I):
        return False
    lines = [line for line in text.splitlines() if line.strip()]
    return len(lines) >= 8 and sum(len(line.split()) <= 4 for line in lines) >= 0.8 * len(lines)


def _prefer_prose(
    query: str, hits: list[dict], result: list[tuple[int, dict]], candidates: dict[int, _Excerpt],
    full_library: bool,
) -> None:
    if re.search(r"\b(?:figs?|figures?|tables?|legends?|diagrams?|plots?|labels?|axes|captions?|compare|comparison|contrast|vs)\b"
                 r"|图(?!案)|表格|表\s*\d|对比|比较|分别", query, re.I):
        return
    for pos in range(1, len(result)):
        current = candidates.get(result[pos][0])
        if not current or not current.diagram or current.whole or current.identifiers:
            continue
        shown = {i for i, _ in result}
        peers = [p for i, p in candidates.items() if i in shown and not p.diagram]
        if not peers:
            continue
        # Preserve the last item of a requested source. In library searches
        # a label without a matching phrase can give way to a missing detail.
        sources = {p.source for p in peers}
        covered = tuple(max(values) for values in zip(*(p.facets for p in peers)))
        options = {}
        for i, alt in candidates.items():
            if i in shown or alt.diagram or not alt.pairs or any(p.quote == alt.quote for p in peers):
                continue
            gain = sum(max(0, a - b) for a, b in zip(alt.facets, covered))
            if alt.source == current.source:
                if len(alt.pairs) <= len(current.pairs) or alt.score < current.score:
                    continue
            elif (not full_library or current.pairs or alt.source not in sources or not alt.measured
                  or alt.score <= current.score or not gain):
                continue
            options[i] = (gain, alt.source == current.source, alt.score)
        if options:
            best = max(options, key=options.get)
            result[pos] = (best, hits[best - 1])


def _prefer_explicit_phrases(
    prompt: str, hits: list[dict], result: list[tuple[int, dict]], candidates: dict[int, _Excerpt],
) -> None:
    """In a library search, a generic third paper can crowd out the requested phrase."""
    if len({p.source for p in candidates.values()}) < 3:
        return
    parts = [_words(part) for part in _parts(prompt)]
    direct = {w for part in parts for w in part}
    phrases = {pair for part in parts for pair in zip(part, part[1:])}
    for pos in range(len(result) - 1, 0, -1):
        index = result[pos][0]
        current = candidates.get(index)
        if not current or current.identifiers or current.pairs or current.whole:
            continue
        shown = {i for i, _ in result}
        rest = [p for i, p in candidates.items() if i in shown and i != index]
        sources = {p.source for p in rest}
        if len(sources) < 2 or current.source in sources:
            continue
        covered = tuple(max(values) for values in zip(*(p.facets for p in rest)))
        needed = (direct & current.terms).difference(*(p.terms for p in rest))
        before = [max(a, b) for a, b in zip(covered, current.facets)]
        for i, alt in candidates.items():
            if i >= index or i in shown or alt.source not in sources or alt.diagram or not alt.pairs & phrases:
                continue
            if not needed <= alt.terms or any(alt.quote == p.quote for p in rest):
                continue
            # No subquestion may lose its best match. At least one must improve.
            after = [max(a, b) for a, b in zip(covered, alt.facets)]
            if before != after and all(a <= b for a, b in zip(before, after)):
                result[pos] = (i, hits[i - 1])
                break


def complementary_excerpts(
    query: str, hits: list[dict], selected: list[tuple[int, dict]],
    *, full_library: bool = False,
) -> list[tuple[int, dict]]:
    """Prefer complementary evidence and keep each excerpt's original citation number."""
    if not 1 < len(selected) < len(hits) <= 160:
        return selected
    facets = _facets(query)
    if not facets:
        return selected
    prompt = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0]
    labels = [re.escape(m[0]) for m in EXPLICIT_IDENTIFIER.finditer(prompt)]
    identifier = re.compile(r"(?<![a-z0-9])(?:" + "|".join(labels) + r")(?![a-z0-9])", re.I) if labels else None
    relevance = [_score_facets([part]) for part in facets]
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
        raw = str(meta.get("local_evidence_excerpt") or "")
        preview = displayed_excerpt(raw, meta) if meta.get("local_excerpt_joined") else raw
        quote = " ".join(preview.split())
        body = str(hit.get("text") or "")[:32_000]
        if not source or not quote or raw not in body:
            continue
        if len(quote) > MAX_PREVIEW and not meta.get("local_excerpt_joined"):
            continue
        # Match terms and units in the same visible sentence. Neither a
        # hidden sentence nor the other side of an omission can supply them.
        sentences = SENTENCE_SPLIT.split(preview.replace(ELLIPSIS, " "))
        pairs = set()
        specific = False
        for sentence in sentences:
            words = _words(sentence)
            matched = phrases.intersection(zip(words, words[1:]))
            pairs.update(matched)
            if matched and re.search(r"\d+\.\d+|\d+\s*(?:%|[a-zA-Z]?[hH]z\b)|\b[kKMG]Hz\b", sentence):
                specific = True
        quality = tuple(max(score(s) for s in sentences) for score in relevance)
        candidates[index] = _Excerpt(
            source, quote, wanted.intersection(_words(quote)), pairs,
            max(quality), any(pattern.search(quote) for pattern in (_MEASUREMENT, _RANGE, _ESTIMATE)),
            quality, raw.strip() == body.strip(), specific, _diagram_labels(preview),
            frozenset(label.casefold() for label in identifier.findall(quote)) if identifier else frozenset(),
        )

    # Preserve the lead and work backwards. Other papers can't make a term
    # redundant. A date, plain count, inequality or decimal is worth keeping
    # even when the quantity lacks a recognized unit.
    result = selected.copy()
    for position in range(len(result) - 1, 0, -1):
        index = result[position][0]
        current = candidates.get(index)
        if not current or (current.specific and current.whole):
            continue
        shown = {i for i, _ in result}
        peers = [p for i, p in candidates.items() if i in shown and i != index and p.source == current.source]
        if not peers:
            continue
        used = {p.quote for p in peers} | {current.quote}
        options = [i for i, p in candidates.items() if i not in shown and p.source == current.source
                   and p.quote not in used]
        if current.identifiers:
            # A large numerical overlap is not a substitute for the named dataset.
            missing = current.identifiers.difference(*(p.identifiers for p in peers))
            options = [i for i in options if missing <= candidates[i].identifiers]
        if current.specific:
            # Keep numerical evidence unless another measured excerpt from
            # this paper covers the same phrase and improves a subquestion
            # without losing any of this excerpt's terms or facet scores.
            if not any(p.specific and current.pairs <= p.pairs for p in peers):
                continue
            better = [i for i in options if candidates[i].specific and candidates[i].measured
                      and current.pairs <= candidates[i].pairs and current.terms <= candidates[i].terms
                      and all(a <= b for a, b in zip(current.facets, candidates[i].facets))
                      and current.facets != candidates[i].facets]
            replacement = max(better, key=lambda i: sum(candidates[i].facets), default=None)
        elif current.whole:
            if (not current.terms or current.measured or re.search(r"(?<![\w,])\d+\b", current.quote)
                    or not current.terms.issubset(word for p in peers for word in p.terms)
                    or not current.pairs.issubset(pair for p in peers for pair in p.pairs)):
                continue
            options = [i for i in options if candidates[i].measured and candidates[i].score > current.score]
            replacement = max(options, key=lambda i: candidates[i].score, default=None)
        else:
            # For a short preview of a larger passage prefer new subquestion
            # coverage over close variants of an already represented answer.
            if hits[index - 1]["meta"].get("local_excerpt_joined"):
                unique = current.terms.difference(*(p.terms for p in peers))
                options = [i for i in options if len(unique - candidates[i].terms) < 2]
            covered = tuple(max(values) for values in zip(*(p.facets for p in peers)))

            def benefit(i: int) -> float:
                item = candidates[i]
                return (sum(max(0, s - best) for s, best in zip(item.facets, covered))
                        + 0.3 * item.score + int(item.measured))

            replacement = max(options, key=benefit, default=None)
            if replacement and benefit(replacement) < benefit(index) + 1:
                continue
        if replacement is not None:
            result[position] = (replacement, hits[replacement - 1])
    if any(p.diagram for p in candidates.values()):
        _prefer_prose(query, hits, result, candidates, full_library)
    if full_library:
        _prefer_explicit_phrases(prompt, hits, result, candidates)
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


def diversify_evidence(
    query: str, hits: list[dict], *, top_k: int, source_slots: dict[str, tuple[int, int]] | None = None,
) -> list[int]:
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
    leaders: dict[int, int] = {}
    evidence = {rank: (key, overlap) for rank, key, overlap, *_ in documents}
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
            ranking = [rank for _, rank in sorted(candidates)]
            leader = ranking[0]
            strength = len(evidence[leader][1].intersection(words))
            leaders[leader] = max(leaders.get(leader, 0), strength)
            rankings.append(ranking)
    if len(rankings) < 2:
        return order
    # Preserve the top answer to the original question. One slot per aspect
    # before a second round prevents a frequent subtopic from monopolizing K.
    selected = balance_leaders(leaders, {i: key for i, (key, _) in evidence.items()}, source_slots or {})[:top_k]
    for level in range(1, max(2, min(4, top_k // 3))):
        for ranking in rankings:
            for rank in ranking[:level + 1]:
                if rank not in selected and len(selected) < top_k:
                    selected.append(rank)
    # Overlapping facets can leave an unallocated slot. Prefer a passage
    # near the top for several parts to another hit on a single broad term.
    if len(selected) < top_k:
        support = Counter(i for ranking in rankings for i in ranking[:4])
        shared = [i for i, count in support.most_common() if count > 1 and i not in selected]
        selected.extend(shared[:top_k - len(selected)])
    for words, _ in facets:
        if len(selected) >= top_k:
            break
        measures = [pattern for kinds, pattern in _MEASURE_TYPES if kinds.intersection(words)]
        if slot := paired_setting_slot(words, measures, evidence, hits, selected):
            selected.insert(*slot)
            break
    # Fill spare slots only. A possessive name on its own is not an answer.
    if len(selected) < top_k:
        prompt = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0].strip()
        for part in _parts(prompt):
            topics = coordinated_topics([part], _words)
            for topic in topics:
                if len(selected) >= top_k:
                    break
                phrases = set(zip(topic, topic[1:]))
                match = next((i for i, _, overlap, pairs, *_ in documents
                              if i not in selected and topic[0] in overlap and phrases & pairs
                              and len(overlap.intersection(topic)) >= 3), None)
                if match is not None:
                    selected.append(match)
            if topics and len(selected) < top_k:
                first = first_subject_passage(part, _words, evidence, selected)
                if first is not None:
                    selected.append(first)
    return selected + [rank for rank in order if rank not in selected]


def split_subquestions(query: str, *, max_parts: int = 4) -> list[str]:
    """Extract independent subquestion clauses for local candidate fan-out."""
    clean = re.split(r"(?im)^QUERY SCOPE:", str(query or ""), maxsplit=1)[0].strip()
    if len(clean) > 1600 or not _facets(clean):
        return []
    raw_parts = [part.strip(" \t\r\n?？；;。！!，,") for part in _parts(clean)]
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


def _covered(part: str, pool: list[tuple[set[str], bool]]) -> bool:
    """Skip another index pass where the pool already contains a coherent lexical match."""
    words = set(_words(part))
    if not words:
        return False
    if any(not w.isascii() for w in words):
        # Check the two scripts independently. A complete local translation
        # should not require phantom CJK n-grams in an English paper.
        latin = {w for w in words if w.isascii() and not w.isdigit()}
        if len(latin) >= 2:
            words = latin
    threshold = len(words) if len(words) <= 6 else math.ceil(len(words) * 0.8)
    quantitative = bool(re.search(_ROLES[0][0], part, re.I))
    return any((not quantitative or measured) and len(words & tokens) >= threshold for tokens, measured in pool)


def _fanout_subquestion_hits(
    prompt_text: str,
    retriever: CandidateRetriever,
    hits: list[dict],
    scores: list[float],
    *,
    top_k: int,
    db_dir: str | Path | None,
    probes_used: list[str],
) -> tuple[list[dict], list[float]]:
    subquestions = split_subquestions(prompt_text)
    if not subquestions:
        return hits, scores
    original = {candidate_identity(h): i for i, h in reversed(list(enumerate(hits)))}
    # Some full-library callers fetch more than the diversification cap.
    # A hit in that tail is still missing from the ranker's working set.
    seen = {key for key, rank in original.items() if rank < 160}
    queried = {q.strip().casefold() for q in probes_used}
    pool = []
    for hit in hits[:max(12, top_k * 2)]:
        if (hit.get("meta") or {}).get("evidence_ready") is False:
            continue
        body = str(hit.get("text") or "")[:3000]
        for start in range(0, len(body), 240):
            window = body[start:start + 400]
            pool.append((set(_words(window)), bool(_MEASUREMENT.search(window))))
    extra = []
    per_sub_k = max(6, min(16, top_k * 2))
    for part in subquestions:
        role_terms, _ = _roles(part)
        given = set(_words(part))
        supplements = [w for w in role_terms if w not in given]
        probes = [" ".join([part, *supplements]) if re.search(r"[\u4e00-\u9fff]", part) else part]
        if db_dir:
            probes.extend([*local_contextual_term_queries(db_dir, part), *local_term_queries(db_dir, part)][:2])
        for probe in probes:
            key = probe.strip().casefold()
            if not key or key in queried or _covered(probe, pool):
                continue
            queried.add(key)
            try:
                sub_hits = retriever.search(probe, top_k=per_sub_k) or []
            except Exception:
                continue
            eligible = []
            for item in sub_hits[:per_sub_k]:
                if not isinstance(item, dict):
                    continue
                meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
                src = str(meta.get("source_path") or item.get("source_path") or "")
                if meta.get("evidence_ready") is False or is_temporary_source_path(src):
                    continue
                if item.get("score") is not None and float(item["score"]) <= 0:
                    continue
                eligible.append(item)
            novel = {candidate_identity(item) for item in eligible} - seen
            if novel:
                seen.update(novel)
                extra.append((eligible, [], ""))
    if not extra:
        return hits, scores
    # Raw BM25 values from shorter prompts are not comparable to the product
    # search's fused ranks. Only the order crosses this boundary, never private aliases.
    merged, _ = merge_expanded_results(
        [(hits, scores, ""), *extra], top_k=len(seen | original.keys()), weights=[1.5] + [1.0] * len(extra),
    )
    # Keep the base ordering as the prior for facet diversification. Reserve
    # room for new passages even when a broad product query has over 160 hits.
    reserved = {key for key in seen if original.get(key, 160) >= 160}
    slots = max(top_k, 160 - len(reserved))

    def priority(item: dict) -> float:
        key = candidate_identity(item)
        return slots - 0.5 if key in reserved else original[key]

    merged.sort(key=priority)
    return merged, [float(h["score"]) for h in merged]


def search_hits_with_fallback(
    prompt_text: str, retriever: CandidateRetriever, top_k: int, settings: Any,
    *, local_db_dir: str | Path | None = None,
    source_slots: dict[str, tuple[int, int]] | None = None, **options: Any,
) -> tuple[list[dict], list[float], str, bool, list[str]]:
    db_dir = local_db_dir or getattr(settings, "db_dir", None)
    labels = numbered_labels(prompt_text)
    if local_db_dir is not None or labels:
        aliases = options.get("local_terms")
        if aliases is None:
            aliases = local_term_queries(db_dir, prompt_text)
        options["local_terms"] = [*aliases, *local_contextual_term_queries(db_dir, prompt_text), *labels]
    hits, scores, query, translated, variants = _product_search(
        prompt_text, retriever, top_k, settings, compound=bool(_facets(prompt_text)), **options,
    )
    if len(scores) != len(hits):
        return hits, scores, query, translated, variants
    hits, scores = _fanout_subquestion_hits(
        prompt_text, retriever, hits, scores, top_k=top_k, db_dir=db_dir,
        probes_used=[*variants, query, *(options.get("local_terms") or [])],
    )
    order = diversify_evidence(prompt_text, hits, top_k=top_k, source_slots=source_slots)
    if labels:
        variants = list(dict.fromkeys([*variants, *labels]))
        owners = statement_sources(prompt_text, labels, hits)
        order.sort(key=lambda i: (not owners[i][0], statement_start(str(hits[i].get("text") or ""), owners[i][1]) is None))
    return [hits[i] for i in order], [scores[i] for i in order], query, translated, variants
