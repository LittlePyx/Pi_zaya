"""Choose an extractive, source-bound preview for offline evidence turns."""

from __future__ import annotations

import re

from kb.chinese_method_evidence import method_targets
from kb.evidence_fields import specific_detail
from kb.evidence_page_spans import PageSpan
from kb.evidence_method_statements import declared_roles, requested_role
from kb.evidence_questions import _words, complete_questions, concepts, local_concepts, question_parts
from kb.evidence_term_mapping import evidence_alignment_tokens
from kb.excerpt_boundaries import (
    ELLIPSIS, EXPLICIT_IDENTIFIER, MAX_PAIRED_PREVIEW, MAX_PREVIEW, SENTENCE_SPLIT, displayed_excerpt,
    measurement_window, numbered_labels, single_page,
    statement_sources, statement_window,
)
from kb.multi_evidence_retrieval import excerpt_relevance
from kb.retrieval_source_scope import source_path_key
from kb.scientific_symbols import requested_symbols, symbol_occurrences
from kb.retrieval_terms import literal_term_pattern

from .excerpt_context import after_heading, cut_by_object, prose_ranges, requests_front_matter
from .excerpt_windows import ExcerptFocus

_STOP = {"how", "what", "when", "which", "where", "why", "show", "does", "paper", "study", "using", "used", "compare"}
_ABSENCE = re.compile(
    r"如果.{0,18}(?:没有|未|不含|不足)|若.{0,12}(?:没有|未|不含|不足)|不要.{0,18}(?:推断|假设|代替|编造)"
    r"|\b(?:if|when)\b.{0,60}\b(?:not|cannot|missing|insufficient|absent|unavailable)\b"
    r"|\b(?:do not|don't)\s+(?:assume|substitute|infer|invent)\b", re.I,
)
_UNIVERSAL = re.compile(r"始终|任意条件|所有.{0,10}(?:都|均)|普遍优于|\b(?:universal(?:ly)?|always|every case)\b", re.I)


def local_scope_notice(query: str, visible: str, *, zh: bool) -> str:
    """Report only what the user can inspect. No inference of absence from a whole paper."""
    if not visible:
        return ""
    universal = _UNIVERSAL.search(query)
    if not (universal or _ABSENCE.search(query)):
        return ""
    for match in EXPLICIT_IDENTIFIER.finditer(query):
        label = match[0]
        if not re.search(r"(?<![a-z0-9])" + re.escape(label) + r"(?![a-z0-9])", visible, re.I):
            if zh:
                return f"本次检索片段的可见部分未包含“{label}”字样，请打开引用页核对实验对象后再使用其中的数值。"
            return (f"The retrieved excerpts shown here do not contain “{label}”. "
                    "To verify the measurements, open the cited pages and look for that identifier.")
    if universal:
        if zh:
            return "本次检索片段未提供适用范围的自动核验结果，请核对原文的例外条件，再判断结论能否推广到所有情形。"
        return ("The retrieved excerpts cannot establish a universal claim automatically. "
                "To verify its scope, open the cited pages and check for exceptions and limits.")
    if zh:
        return "本次检索片段未提供逐项核验结果，请核对原文的实验条件和指标，缺少对应数据时不要用其他数值代替。"
    return ("The retrieved excerpts do not automatically confirm that all conditions match. "
            "To verify the result, open the cited pages and check the conditions and metric.")


def local_evidence_quote(hit: dict) -> str:
    """Use the same source window for sentence selection, storage and replay."""
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    if "printed_equation_tag" in meta or meta.get("local_equation_image"):
        return ""
    excerpt = meta.get("citation_plan_evidence_quote") or meta.get("local_evidence_excerpt")
    return str(excerpt or hit.get("text") or "")[:900]


def bilingual_support(query: str, hit: dict, *, check_detail: bool) -> tuple[int, bool]:
    """Match independent local concepts in one literal sentence of one question."""
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    raw = str(meta.get("local_evidence_excerpt") or "")
    if (not re.search(r"[\u4e00-\u9fff]", query) or meta.get("local_phrase_match")
            or meta.get("citation_plan_evidence_quote") or not single_page(meta) or not raw
            or raw not in str(hit.get("text") or "") or meta.get("evidence_ready") is False):
        return 0, False
    if not meta.get("local_excerpt_joined") and len(raw) > MAX_PREVIEW:
        return 0, False
    shown = displayed_excerpt(raw, meta) if meta.get("local_excerpt_joined") else raw
    if not shown:
        return 0, False
    facets = question_parts(query)
    # A comma may split the action from its object. Count those concepts
    # together only inside a verified, independent current-paper question.
    if check_detail and query.count("？") == 3:
        facets.extend(p for p in complete_questions(query) if p not in facets)
    groups = [(p, local_concepts(p)) for p in facets if not any(w.isascii() for w in p.direct)]
    best, detail = 0, False
    check_detail = check_detail and not any(meta.get(k) for k in (
        "structured_kind", "local_table_row", "local_figure_tag", "excerpt_left_clipped", "excerpt_right_clipped",
    ))
    for s in SENTENCE_SPLIT.split(shown.replace(ELLIPSIS, "\n\n")):
        # Normalize only for this bilingual check. The English sentence scorer
        # distinguishes participation in a stage from the schedule itself.
        normalized = re.sub(r"\bpre[ -]trained\b", "pretrained", s, flags=re.I)
        words = set(concepts(_words(normalized)))
        for part, group in groups:
            matched = sum(bool(words & terms) for terms in group)
            best = max(best, matched)
            if check_detail and matched >= 2 and specific_detail(part, words, s):
                detail = True
    return best, detail


def bilingual_overlap(query: str, hit: dict) -> int:
    return bilingual_support(query, hit, check_detail=False)[0]


def local_method_statement(query: str, hit: dict) -> str:
    """Only an original, visible statement can support a generic current-paper question."""
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    raw = str(meta.get("local_evidence_excerpt") or "")
    if (not raw or not single_page(meta) or meta.get("evidence_ready") is False or meta.get("structured_kind")
            or meta.get("local_phrase_match") or meta.get("citation_plan_evidence_quote") or meta.get("local_companion_of")
            or meta.get("excerpt_left_clipped") or meta.get("excerpt_right_clipped") or meta.get("local_excerpt_joined")
            or len(raw) > MAX_PREVIEW or raw not in str(hit.get("text") or "")):
        return ""
    roles = [requested_role(part) for part in question_parts(query)]
    if not any(roles):
        if any(t.score(raw) >= 5 for t in method_targets(query)) and any(
            raw == s.strip() for s in SENTENCE_SPLIT.split(hit["text"][:32_000])
        ):
            return "method"
        return ""
    statements = declared_roles(raw)
    if not statements or not any(raw == s.strip() for s in SENTENCE_SPLIT.split(hit["text"][:32_000])):
        return ""
    return next((role for role in roles if role in statements), "")


def passage_body(text: str) -> str:
    """A matching heading alone is insufficient to quote the adjacent prose."""
    return re.sub(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+[^\n]*$", "\n", text[:32_000])


def _whole_symbol_sentence(text: str) -> bool:
    """Only grant the longer window to a single, uninterrupted original sentence."""
    return bool(12 <= len(text) <= MAX_PAIRED_PREVIEW and text.count("$") % 2 == 0
                and not re.search(r"[\r\n]|\[\s*\d+[\d, –-]*\]|\[Source passage\b|!\[|\.{3}|…", text, re.I)
                and re.match(r'^[A-Z\u3400-\u9fffΔ∆δ$]', text)
                and re.search(r'[.!?。！？][”’")]?$', text)
                and not SENTENCE_SPLIT.search(text))


def explicit_symbol_quote(hit: dict) -> str:
    meta = hit.get("meta") or {}
    text = str(meta.get("local_evidence_excerpt") or "")
    if (meta.get("local_symbol_sentence") is not True or not single_page(meta)
            or meta.get("citation_plan_evidence_quote") or meta.get("excerpt_left_clipped")
            or meta.get("excerpt_right_clipped") or not _whole_symbol_sentence(text)
            or not any(symbol_occurrences(text))):
        return ""
    body = passage_body(str(hit.get("text") or ""))
    return text if any(body[a:b].strip() == text for a, b in prose_ranges(body)) else ""


def _preview(sentence: str, position: int, limit: int = MAX_PREVIEW) -> tuple[str, bool, bool]:
    if len(sentence) <= limit:
        return sentence, False, False
    start = min(max(position - limit // 3, 0), len(sentence) - limit)
    if start and (space := sentence.find(" ", start, min(start + 45, position))) >= 0:
        start = space + 1
    end = start + limit
    if end < len(sentence) and (space := sentence.rfind(" ", end - 45, end)) > position:
        end = space
    start, end = measurement_window(sentence, start, end, limit)
    return sentence[start:end].strip(), start > 0, end < len(sentence)


def prepare_local_passages(
    hits: list[dict], query: str, variants: list[str], aliases: list[str], *, exact_lookup: bool = False,
) -> list[dict]:
    """Prefer whole queried phrases before term overlap, retaining original citation order."""
    focus = {q.strip().casefold() for q in (query, *aliases) if q.strip()}
    phrases = {q: literal_term_pattern(q, passage=True) for q in focus.union(t.strip().casefold() for t in variants)
               if 2 <= len(q) <= 120}
    terms = {t for t in evidence_alignment_tokens(" ".join([query, *variants, *aliases]))
             if len(t) >= 3 and t not in _STOP}
    relevance = None if exact_lookup else excerpt_relevance(query)
    questions = ExcerptFocus(query) if relevance and not aliases else None
    labels = [] if exact_lookup else numbered_labels(query)
    symbols = () if exact_lookup or aliases or labels else requested_symbols(query)
    owners = statement_sources(query, labels, hits) if labels else []
    keep_header = exact_lookup or aliases or labels or symbols or (
        questions.include_front_matter if questions else requests_front_matter(query)
    )
    seen: dict[str, set[str]] = {}
    matched = []
    result = []
    for index, hit in enumerate(hits):
        page_span = hit.get("_page_span")
        if page_span is not None:
            hit = hit.copy()
            hit.pop("_page_span")
        meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
        if meta.get("local_equation_image"):
            result.append(hit)
            continue
        if meta.get("citation_plan_evidence_quote"):
            result.append(hit)
            if any(p.search(str(meta["citation_plan_evidence_quote"])) for t, p in phrases.items() if t in focus):
                matched.append(hit)
            continue
        source = source_path_key(meta.get("source_path"))
        earlier = seen.get(source)
        local_labels = owners[index][1] if owners else []
        if questions or local_labels or isinstance(page_span, PageSpan):
            text = str(hit.get("text") or "")
            window = statement_window(text, local_labels, meta) if local_labels else None
            if (not labels and not exact_lookup and not aliases and isinstance(page_span, PageSpan) and single_page(meta)
                    and 0 <= page_span.start < page_span.end <= len(text) and page_span.end - page_span.start <= MAX_PREVIEW):
                window = {"local_evidence_excerpt": text[page_span.start:page_span.end]}
            if not window and questions:
                window = questions.select(text, earlier or set(), same_page=single_page(meta))
            if window:
                quote = window["local_evidence_excerpt"]
                preview = displayed_excerpt(quote, {**meta, **window}) or quote
                for sentence in SENTENCE_SPLIT.split(preview.replace(ELLIPSIS, " ")):
                    seen.setdefault(source, set()).add(" ".join(sentence.split()))
                result.append({**hit, "meta": {**meta, **window}})
                continue
        best = alternate_score = (0, 0, 0, 0)
        chosen = alternate = None
        body = passage_body(str(hit.get("text") or ""))
        for a, b in prose_ranges(body):
            sentence = body[a:b].strip()
            if not keep_header and "\n" in sentence:
                prose = after_heading(sentence)
                if prose != sentence and terms & evidence_alignment_tokens(prose):
                    sentence = prose
            if len(sentence) < 10 or "![" in sentence or sentence.startswith(("#", "<!--", "![", "|", "$$")):
                continue
            low = sentence.casefold()
            exact = {term: found.start() for term, pattern in phrases.items() if (found := pattern.search(sentence))}
            direct = [pos for term, pos in exact.items() if term in focus]
            complete = False
            if symbols:
                offsets = [at for symbol, at in symbol_occurrences(sentence) if symbol in symbols]
                direct.extend(offsets)
                complete = bool(offsets and len(symbols) == 1 and single_page(meta) and _whole_symbol_sentence(sentence))
            overlap = terms & evidence_alignment_tokens(sentence)
            if not direct and not exact and not overlap:
                continue
            focus_score = relevance(sentence) if relevance else 0
            local_score = len(overlap) + focus_score
            score = (2 if complete else int(bool(direct)), len(exact), local_score, -abs(len(sentence) - 145))
            consider_alternate = earlier and focus_score >= 2 and score > alternate_score
            if score <= best and not consider_alternate:
                continue
            if direct or exact:
                offset = min(direct or exact.values())
            else:
                offset = min((low.index(t) for t in overlap if t in low), default=0)
            quote, left, right = _preview(sentence, offset, MAX_PAIRED_PREVIEW if complete else MAX_PREVIEW)
            right = right or cut_by_object(body, a + len(body[a:b].rstrip()))
            if not quote:
                continue
            candidate = {**meta, "local_evidence_excerpt": quote, "excerpt_left_clipped": left, "excerpt_right_clipped": right}
            if complete:
                candidate.update(local_symbol_sentence=True, anchor_match_score=4.0)
            if score > best:
                best, chosen = score, candidate
            if consider_alternate and " ".join(quote.split()) not in earlier:
                alternate_score, alternate = score, candidate
        # For overlapping chunks keep the strongest result unless it repeats
        # an earlier quote and another sentence meets the same phrase tier.
        if (chosen and earlier and " ".join(chosen["local_evidence_excerpt"].split()) in earlier
                and alternate and best[:2] == alternate_score[:2]):
            chosen = alternate
        if chosen and best[0]:
            chosen["local_phrase_match"] = True
            matched.append({**hit, "meta": chosen})
        if chosen and source and relevance:
            seen.setdefault(source, set()).add(" ".join(chosen["local_evidence_excerpt"].split()))
        result.append({**hit, "meta": chosen} if chosen else hit)
    # A whole-query glossary lookup needs the queried concept, not a loose
    # match on one word of its translation. Keep the normal ranking otherwise.
    return matched if exact_lookup else result
