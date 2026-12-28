"""Diversify local candidates and fill missing subquestions through the same scoped retriever."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from kb.candidate_retriever import CandidateRetriever
from kb.chinese_method_evidence import method_targets
from kb.evidence_coverage import Excerpt as _Excerpt, prioritize_coverage, ranking_body
from kb.evidence_method_display import prefer_visible_statement
from kb.evidence_methods import method_requests, prioritize_methods
from kb.evidence_page_repeats import replace_page_repeat
from kb.evidence_priorities import focused_candidates
from kb.evidence_questions import (
    _ESTIMATE, _EXPERIMENT_ID, _MEASUREMENT, _MEASURE_TYPES, _RANGE, _ROLES, _facets, _parts, _roles, _words,
    _CJK_STOP, _INSTRUCTION, _names, complete_questions, excerpt_words, local_concepts,
)
from kb.evidence_rank_slots import balance_leaders, coordinated_topics, first_subject_passage, paired_setting_slot
from kb.excerpt_boundaries import (
    ELLIPSIS, EXPLICIT_IDENTIFIER, MAX_PREVIEW, SENTENCE_SPLIT, displayed_excerpt, numbered_labels,
    statement_sources, statement_start,
)
from kb.product_query_policy import candidate_identity, merge_expanded_results, search_hits_with_fallback as _product_search
from kb.reading_terms import probe_forms
from kb.render_computation_cache import with_render_computation_cache
from kb.retrieval_source_scope import source_path_key
from kb.retrieval_terms import local_contextual_term_queries, local_term_queries
from kb.retriever import BM25Retriever
from kb.source_filters import is_temporary_source_path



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
        words = excerpt_words(sentence)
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
    *, full_library: bool = False, render_preview: Callable[[dict], str] | None = None,
    rendered: list[dict] | None = None,
) -> list[tuple[int, dict]]:
    """Prefer complementary evidence and keep each excerpt's original citation number."""
    if not 1 < len(selected) < len(hits) <= 160:
        return selected
    facets = _facets(query)
    if not facets:
        return replace_page_repeat(query, hits, selected, render_preview)
    prompt = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0]
    labels = [re.escape(m[0]) for m in EXPLICIT_IDENTIFIER.finditer(prompt)]
    identifier = re.compile(r"(?<![a-z0-9])(?:" + "|".join(labels) + r")(?![a-z0-9])", re.I) if labels else None
    # For a single named experiment, an unshown measurement that explicitly
    # names another one must not enter via any of the replacement passes.
    # Keep the original ranking, visible citations and comparisons intact.
    single_experiment = (identifier and len(set(labels)) == 1 and _EXPERIMENT_ID.search(prompt)
                         and not re.search(r"\b(?:compare|contrast|other|another|versus|vs)\b|对比|比较|另", prompt, re.I))
    initial = {i for i, _ in selected}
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
        if (single_experiment and index not in initial and _EXPERIMENT_ID.search(quote)
                and not identifier.search(quote) and _MEASUREMENT.search(quote)):
            continue
        # Match terms and units in the same visible sentence. Neither a
        # hidden sentence nor the other side of an omission can supply them.
        sentences = SENTENCE_SPLIT.split(preview.replace(ELLIPSIS, " "))
        pairs = set()
        specific = False
        for sentence in sentences:
            words = excerpt_words(sentence)
            matched = phrases.intersection(zip(words, words[1:]))
            pairs.update(matched)
            if matched and re.search(r"\d+\.\d+|\d+\s*(?:%|[a-zA-Z]?[hH]z\b)|\b[kKMG]Hz\b", sentence):
                specific = True
        quality = tuple(max(score(s) for s in sentences) for score in relevance)
        candidates[index] = _Excerpt(
            source, quote, wanted.intersection(excerpt_words(quote)), pairs,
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
                phrases_left = current.pairs.difference(*(p.pairs for p in peers))
                if phrases_left and not current.diagram:
                    options = [i for i in options if phrases_left <= candidates[i].pairs or
                               (candidates[i].measured and not current.measured and not candidates[i].pairs.intersection(
                                   pair for p in peers for pair in p.pairs))]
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
    prioritize_coverage(prompt, hits, result, candidates, original=selected, full_library=full_library)
    if render_preview and not full_library and result == selected:
        prefer_visible_statement(prompt, hits, result, candidates, render_preview, rendered=rendered)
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
    methods: bool = False, stable_subparts: bool = False,
) -> list[int]:
    """Return source-preserving indices. Unmatched questions keep the original order."""
    order = list(range(len(hits)))
    if len(hits) < 3 or top_k < 2:
        return order
    facets = _facets(query)
    if not facets:
        return order
    bodies = [ranking_body(h, query) for h in hits[:160]]
    _abbreviations(facets, bodies)
    terms = set().union(*(words for words, _ in facets))
    wants_quantity = any(quantity for _, quantity in facets)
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
        words = excerpt_words(body)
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
        measured = wants_quantity and bool(_MEASUREMENT.search(body))
        documents.append((rank, key, overlap, pairs, measured, density, words))
    if not documents:
        return order
    weights = {word: 1 + math.log((1 + len(documents)) / (1 + freq)) for word, freq in frequencies.items()}
    rankings = []
    requests = method_requests(query) if (
        methods and not labels and not source_slots and 4 <= top_k <= 20 and len(sources) == 1 and len(hits) <= 160
        and all(source_path_key((h.get("meta") or {}).get("source_path")) in sources for h in hits)
    ) else []
    pools = []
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
        if requests:
            pools.append(candidates)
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
    # In a single paper the same three independent requests can compete for
    # two remaining places. Break such ties by the original retrieval rank,
    # never by the question's position. Preserve explicit ordering and anaphora.
    independent = (len(facets) == 3 and query.count("？") == 3
                   and not _ORDERED.search(query) and "`" not in query)
    # Commas can add facets to an otherwise complete question. When the
    # wording has to stay in place, settle only the competition for slots.
    stable = independent or (stable_subparts and 4 <= len(facets) <= 6)
    if stable and len(sources) == 1 and not source_slots and len(rankings) == len(facets):
        rankings.sort(key=lambda ranks: ranks[:top_k])
        leaders = dict(sorted(leaders.items()))
    selected = balance_leaders(leaders, {i: key for i, (key, _) in evidence.items()}, source_slots or {})[:top_k]
    for level in range(1, max(2, min(4, top_k // 3))):
        for ranking in rankings:
            for rank in ranking[:level + 1]:
                if rank not in selected and len(selected) < top_k:
                    selected.append(rank)
    # A single sentence giving both settings is stronger than two more
    # topic mentions. Keep the lead and each subquestion's first two choices.
    for words, _ in facets:
        if len(selected) >= top_k:
            break
        measures = [pattern for kinds, pattern in _MEASURE_TYPES if kinds.intersection(words)]
        if slot := paired_setting_slot(words, measures, evidence, hits, selected):
            selected.insert(*slot)
            break
    # Overlapping facets can leave an unallocated slot. Prefer a passage
    # near the top for several parts to another hit on a single broad term.
    if len(selected) < top_k:
        support = Counter(i for ranking in rankings for i in ranking[:4])
        shared = [i for i, count in support.most_common() if count > 1 and i not in selected]
        selected.extend(shared[:top_k - len(selected)])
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
    result = selected + [rank for rank in order if rank not in selected]
    return prioritize_methods(requests, bodies, pools, result) if requests else result


_ORDERED = re.compile(
    r"""["“”「」『』‘’'\n\r?！!；;。]|优先|依次|按顺序|首先|然后|接着|上面|前者|后者|上述|该|其|它|同一|分别对应|前一|上一"""
    r"|对比|比较|再问|先问|继续|之前|接下来|在此|相比|这些|这一|这个|那些|以上|此时|此处|后续|两者|同样|另外"
    r"|二者|这两|那两|前述|上文|依序|按序|顺次|原序|(?:按|依照|保持)[^，？]{0,10}(?:顺序|次序)"
    r"|第[一二三123]|(?:^|？)\s*(?:[\d（一二三]|先|再|那|还|又|并|而|此|其中|前|后|有多少|多少|为何如此)"
    r"|\b(?:first|then|previous|latter|former|above|these|those|it|that|this|respectively)\b", re.I,
)


def _experiment_probe(prompt: str) -> str | None:
    """Give a self-contained procedure, setup and outcome one internal lookup order."""
    parts = complete_questions(prompt)
    order: dict[int, str] = {}
    for part in parts:
        text = part.text
        # A relative position inside a named operation is not an earlier
        # question. A pair of operations can bind "both" within this question.
        guard = re.sub(r"(处理|使用|来自|融合|利用)上一(?=尺度|层|级|帧)", r"\1", text)
        if re.match(r"[^，]{2,40}后再[^，]{1,15}，", text):
            guard = re.sub(r"这两(?=个(?:方向|步骤|阶段|操作))", "", guard)
        guard = re.sub(r"比较(?=(?:的是|的|了)?(?:哪|什么|何种))", "", guard)
        guard = re.sub(r"相比(?=(?:已有|现有)(?:最佳)?(?:方法|模型|算法))", "", guard)
        guard = re.sub(r"([与和跟][^，？]{1,48})相比", r"\1", guard)
        # A stage of a named procedure and a comparison within a question
        # are local. References to another question are always order-sensitive.
        if "在第" in text and any(
            re.search(r"(?<![A-Za-z0-9-])" + re.escape(name) + r"(?![A-Za-z0-9-])",
                      text.partition("在第")[0], re.I) for name in part.names
        ):
            guard = re.sub(r"在第[一二三123](?=阶段(?:用|使用|采用|通过|如何|引入|训练|处理))", "在", guard, count=1)
        guard = re.sub(r"指标比较(?=[^，？]{2,20}[与和][^，？]{2,20}(?:效果|性能|表现))", "指标", guard)
        guard = re.sub(r"((?:学习|生成|训练|构建|提取)[^，？]{2,12})，使其(?=捕捉|表示|学习|提取)", r"\1，使", guard)
        methods = len(part.names) >= 2 and re.search(
            r"[A-Za-z0-9_-]\s*[与和]\s*[A-Za-z][^，？]*(?:方式|方法|机制).*(?:不同|差异)", text,
        )
        if methods:
            guard = re.sub(r"^((?:按|根据|依据)[^，？]{1,16}的)比较，", r"\1，", guard)
        if _ORDERED.search(guard):
            return None
        # A setting alone, e.g. an omitted model's learning rate, must
        # never migrate across two different subjects.
        concrete = len(local_concepts(part))
        explicit_result = "本文方法" in text and "测试数据集" in text and "表现" in text
        if not part.names and not explicit_result and (concrete < 2 or len(_words(text)) < 6):
            return None
        if "相比" in text:
            # A named baseline alone can leave the subject of the result implicit.
            baseline, _, outcome = text.partition("相比")
            other_names = {name for other in parts if other != part for name in other.names}
            if other_names.intersection(_names(baseline)):
                return None
            result = re.split(r"[，,]", outcome, maxsplit=1)
            if len(result) < 2 or not _names(result[1]) or concrete < 2:
                return None
        purpose = re.search(
            r"^为(?:了)?(?:提高|提升|增强|改善|降低)[^，？]+，[^，？]*(?:引入|采用|使用).*(?:哪种|什么)", text,
        )
        if not part.numeric and (methods or (concrete >= 2 and purpose)):
            role = 0
        elif (part.names and re.search(r"框架|软件", text) and re.search(r"硬件|显卡|GPU|设备", text)
              and _names(re.split(r"框架|软件|硬件|显卡|GPU|设备", text, maxsplit=1)[0])):
            role = 1
        elif {"training", "test"} <= part.conditions and re.search(
            r"(?:测试集|测试数据).*(?:训练集|训练数据)|(?:训练集|训练数据).*(?:测试集|测试数据)", text,
        ):
            role = 1
        elif re.search(r"优[势于]|比较|效果|表现|提高|提升|改进|改善|变化|影响|相比|(?:得分|分数|指标).*(?:差异|不同|最佳|最好)", text):
            role = 2
        elif part.numeric and ("training" in part.conditions or "step" in part.keywords):
            role = 1
            if not part.names and not re.search(
                r"(?:训练集|数据集).*(?:裁剪|增广|采样|缩放)|(?:模型|网络).*(?:训练和推理|推理和训练).*(?:时间步|步数)"
                r"|训练[^，？]{1,12}(?:网络|模型).*(?:尺寸|批量).*(?:步数|迭代)", text,
            ):
                return None
        elif (not part.numeric and concrete >= 2 and re.search(r"如何|怎样|作用|哪些|什么|怎么|表述为哪", text)
              and (part.names or not re.match(r"如何|怎样|怎么|用了|使用了", text))):
            role = 0
        else:
            return None
        order[role] = text
    if len(order) != 3:
        return None
    return "".join(order[i] + "？" for i in range(3))


def _lookup_order(prompt: str) -> tuple[str, bool]:
    """Return the internal probe and whether to break ties only after splitting the original."""
    if (len(prompt) > 1600 or prompt.count("？") != 3 or not prompt.endswith("？")
            or "`" in prompt):
        return prompt, False
    if re.search(r"(?:上|下|前|后)(?:一|个|[两三]){0,2}(?:题|问|条|个问题)|按题序|按原题|先回答|后回答", prompt):
        return prompt, False
    comparison = bool(_ORDERED.search(prompt))
    if comparison:
        # Check ordering instructions and anaphora even inside a comparison.
        # Only the guard sees these substitutions. Keep both subjects intact.
        guard = re.sub(r"对比(?=实验)|其他(?=[^，？]{0,14}(?:方法|模型|算法))", "", prompt)
        guard = re.sub(r"([与和跟][^，？]{1,48})相比", r"\1", guard)
        if _ORDERED.search(guard):
            return _experiment_probe(prompt) or prompt, False
    clauses = [s.strip() for s in prompt[:-1].split("？")]
    # A comma can separate a condition from its question. Keep the whole
    # question together here, even when the facet scorer splits it further.
    if len(set(clauses)) != 3 or any(clause.endswith("呢") for clause in clauses):
        return prompt, False
    subjects = set()
    for clause in clauses:
        if any(_INSTRUCTION.match(piece.strip()) for piece in re.split("[，,]", clause)):
            return prompt, False
        roles, _ = _roles(clause)
        names = _names(clause)
        subjects.add(names)
        if (not re.search(r"[\u4e00-\u9fff]", clause) or len(_words(clause)) < 2
                or not (roles or names)):
            return prompt, False
    # An unnamed follow-up can inherit a subject from its left neighbour.
    # Moving it past a second named subject would change that binding.
    if comparison or (() in subjects and len(subjects) == 3):
        return _experiment_probe(prompt) or prompt, True
    return "".join(part + "？" for part in sorted(clauses)), False


def independent_lookup(prompt: str) -> str:
    """Canonicalize only the internal BM25 probe for self-contained Chinese questions."""
    return _lookup_order(prompt)[0]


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


def _covered(part: str, pool: list[tuple[set[str], str]]) -> bool:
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
    quantitative = bool(_ROLES[0][0].search(part))
    return any(len(words & tokens) >= threshold and (not quantitative or _MEASUREMENT.search(window))
               for tokens, window in pool)


_PROBE_WORDS = re.compile(r"使用|可以|采用|达到|用来|作者|文中|提到|解释|描述")


def _covered_by_sentence(probe: str, pool: list[tuple[set[str], str]]) -> bool:
    """Adjacent statements in a 400-character retrieval window cannot jointly skip a method probe."""
    for tokens, window in pool:
        if not _covered(probe, [(tokens, window)]):
            continue
        sentences = [(set(_words(s)), s) for s in SENTENCE_SPLIT.split(window) if s.strip()]
        if _covered(probe, sentences):
            return True
    return False


def _role_probe(part: str, supplements: list[str], *, library_bm25: bool) -> str:
    """Keep a short bilingual follow-up from matching on individual question particles."""
    if not re.search(r"[\u4e00-\u9fff]", part):
        return part
    # Only the additional local lookup uses this form. The prompt, initial
    # query, named subjects, quoted text and user glossary remain untouched.
    if (library_bm25 and supplements and not _names(part) and not re.search(r"""["“”「」『』‘’'`]""", part)
            and len(set(supplements) | {t for t in _words(part) if t.isascii() and t.isalpha()}) >= 2):
        part = " ".join(_CJK_STOP.sub(" ", _PROBE_WORDS.sub(" ", part)).split()) or part
    return " ".join([part, *supplements])


def _fanout_subquestion_hits(
    prompt_text: str,
    retriever: CandidateRetriever,
    hits: list[dict],
    scores: list[float],
    *,
    top_k: int,
    db_dir: str | Path | None,
    probes_used: list[str],
    full_library: bool = False,
    check_methods: bool = False,
    stable_subparts: bool = False,
) -> tuple[list[dict], list[float]]:
    # When subject binding requires the original order, commas may push
    # the last question past the usual four probes. Keep the glossary budget.
    complete = stable_subparts and not full_library and isinstance(retriever, BM25Retriever)
    subquestions = split_subquestions(prompt_text, max_parts=6 if complete else 4)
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
            pool.append((set(_words(window)), window))
    extra = []
    per_sub_k = max(6, min(16, top_k * 2))
    method_parts = ({t.part.text for t in method_targets(prompt_text)}
                    if check_methods and prompt_text.count("？") == 3 else set())
    for index, part in enumerate(subquestions):
        role_terms, _ = _roles(part)
        given = set(_words(part))
        supplements = [w for w in role_terms if w not in given]
        if (supplements and not full_library and isinstance(retriever, BM25Retriever)
                and not re.search(r"""["“”「」『』‘’'`]""", part)):
            supplements = probe_forms(supplements)
        probes = [_role_probe(part, supplements, library_bm25=full_library and isinstance(retriever, BM25Retriever))]
        if db_dir and index < 4:
            probes.extend([*local_contextual_term_queries(db_dir, part), *local_term_queries(db_dir, part)][:2])
        for probe in probes:
            key = probe.strip().casefold()
            check = _covered_by_sentence if part in method_parts and probe == probes[0] else _covered
            if not key or key in queried or check(probe, pool):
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


@with_render_computation_cache
def search_hits_with_fallback(
    prompt_text: str, retriever: CandidateRetriever, top_k: int, settings: Any,
    *, local_db_dir: str | Path | None = None,
    source_slots: dict[str, tuple[int, int]] | None = None, full_library: bool = False,
    current_paper: bool = False, **options: Any,
) -> tuple[list[dict], list[float], str, bool, list[str]]:
    db_dir = local_db_dir or getattr(settings, "db_dir", None)
    labels = numbered_labels(prompt_text)
    if local_db_dir is not None or labels:
        aliases = options.get("local_terms")
        if aliases is None:
            aliases = local_term_queries(db_dir, prompt_text)
        options["local_terms"] = [*aliases, *local_contextual_term_queries(db_dir, prompt_text), *labels]
    stable_subparts = False
    local_bm25 = (current_paper and not full_library and not source_slots and not options.get("local_terms")
                    and not getattr(settings, "text_api_key", None) and isinstance(retriever, BM25Retriever))
    if local_bm25:
        prompt_text, stable_subparts = _lookup_order(prompt_text)
    hits, scores, query, translated, variants = _product_search(
        prompt_text, retriever, top_k, settings, compound=bool(_facets(prompt_text)), **options,
    )
    if len(scores) != len(hits):
        return hits, scores, query, translated, variants
    hits, scores = _fanout_subquestion_hits(
        prompt_text, retriever, hits, scores, top_k=top_k, db_dir=db_dir,
        probes_used=[*variants, query, *(options.get("local_terms") or [])], full_library=full_library,
        check_methods=local_bm25, stable_subparts=stable_subparts,
    )
    focus = not labels and not options.get("local_terms") and isinstance(retriever, BM25Retriever)
    order = diversify_evidence(prompt_text, hits, top_k=top_k, source_slots=source_slots, methods=focus,
                               stable_subparts=stable_subparts)
    if focus:
        hits, scores, order = focused_candidates(
            prompt_text, retriever, hits, scores, order, top_k=top_k, slots=source_slots or {}, full_library=full_library,
            current_paper=current_paper and not getattr(settings, "text_api_key", None),
        )
    if labels:
        variants = list(dict.fromkeys([*variants, *labels]))
        owners = statement_sources(prompt_text, labels, hits)
        order.sort(key=lambda i: (not owners[i][0], statement_start(str(hits[i].get("text") or ""), owners[i][1]) is None))
    return [hits[i] for i in order], [scores[i] for i in order], query, translated, variants
