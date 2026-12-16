"""Keep detached table cells and thanks from displacing an explicit method statement."""
from __future__ import annotations

from collections.abc import Callable
import re

from kb.evidence_coverage import bibliography_fragment, fixed_selection, ranking_body
from kb.evidence_method_balance import distinctive_terms
from kb.evidence_methods import is_method_statement
from kb.evidence_questions import QuestionPart, question_parts
from kb.excerpt_boundaries import BLOCK_BOUNDARY, MAX_PREVIEW, SENTENCE_SPLIT, numbered_labels
from kb.product_query_policy import candidate_identity

_DIRECT = re.compile(
    r"\b(?:table|row|column|entry|appendix|grant|fund(?:s|ed|ing)?|sponsor\w*|acknowledg\w*|support\w*|"
    r"reference\w*|bibliography|compare|contrast|versus|vs|other|another|different)s?\b"
    r"|表(?:[格中内]|\s*\d)|第.{1,4}[行列]|资助|赞助|基金|致谢|参考文献|比较|对照|对比|另一|不同", re.I,
)
_THANKS = re.compile(r"(?im)^[ \t#*]*(?:acknowledg(?:e)?ments?|funding|致谢|经费支持)[ \t*:：.。]*$")
_ACTION = re.compile(
    r"\bwe (?:also )?(?:use[ds]?|employ(?:ed)?|apply|applied|adopt(?:ed)?|chose|choose)\b"
    r"|(?:我们|本研究|本文)(?:采用|使用|选择)", re.I,
)


def _incidental(text: str) -> bool:
    text = text.strip()
    if _THANKS.search(text):
        return True
    if "\n" in text or len(text) > 300 or text.count(" & ") < 3:
        return False
    return all(0 < len(cell.split()) <= 3 for cell in text.split(" & "))


def _follow_up(parts: list[QuestionPart], prompt: str) -> set[str]:
    if (len(parts) < 2 or not parts[0].names or _DIRECT.search(prompt) or numbered_labels(prompt)
            or any(p.context != parts[0].names or p.conditions or p.numeric for p in parts[1:])):
        return set()
    return {w for p in parts[1:] for w in distinctive_terms(p.text) if len(w) >= 4}


def _reported_method(body: str, wanted: set[str]) -> str:
    """Match the action and the explicitly requested term within one complete sentence."""
    for sentence in SENTENCE_SPLIT.split(body[:6000]):
        s = sentence.strip()
        if (25 <= len(s) <= MAX_PREVIEW and s.endswith((".", "。")) and _ACTION.search(s)
                and is_method_statement(s) and not BLOCK_BOUNDARY.search(s)
                and not bibliography_fragment(s) and wanted & distinctive_terms(s)):
            return s
    return ""


def _identifies(text: str, subject: QuestionPart) -> bool:
    phrase = " ".join(subject.names)
    return bool(re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text.casefold()))


def prefer_report(
    prompt: str, parts: list[QuestionPart], rows: list[dict], scores: list[list[float]], ranked: list[int], limit: int,
) -> tuple[int, int, str] | None:
    """A stronger statement can replace an unstructured row, never a requested table."""
    head = ranked[:limit]
    if len(ranked) <= limit or limit < 4:
        return None
    weak = [i for i in head[1:] if max(scores[i]) < 2.8]
    if not weak or not (wanted := _follow_up(parts, prompt)):
        return None
    source = candidate_identity(rows[head[0]])[0]
    owners = [i for i in head if candidate_identity(rows[i])[0] == source]
    if not source or len(owners) < 2 or max(scores[i][0] for i in owners) < 7:
        return None
    texts = [ranking_body(rows[i], prompt) for i in owners]
    body = " ".join(texts)
    matches = {text for text in texts if _identifies(text, parts[0])}
    if not matches:
        return None
    terms = distinctive_terms(prompt)
    unique = terms - distinctive_terms(body)
    options = []
    for i in weak:
        text = str(rows[i].get("text") or "")
        if i in owners or fixed_selection(rows[i]):
            continue
        common = terms.intersection(distinctive_terms(text))
        if common & unique:
            continue
        noise = _incidental(text)
        if noise or (len(matches) > 1 and len(common) == 1 and not _ACTION.search(text)):
            # Clear the earliest detached row first. Among ordinary
            # passages displace only the weakest incidental term.
            options.append((not noise, ranked.index(i) if noise else max(scores[i]), -ranked.index(i), i))
    if not options:
        return None
    old = min(options)[-1]
    for i in ranked[limit:]:
        if candidate_identity(rows[i])[0] != source or fixed_selection(rows[i]):
            continue
        sentence = _reported_method(ranking_body(rows[i], prompt), wanted)
        if not sentence or sentence in body:
            continue
        return old, i, sentence
    return None


def prefer_visible_report(
    prompt: str, hits: list[dict], selected: list[tuple[int, dict]], preview: Callable[[dict], str],
) -> None:
    if len(selected) != 4 or not 4 < len(hits) <= 6:
        return
    if any(fixed_selection(h) for h in hits):
        return
    shown = {index for index, _ in selected}
    parts = question_parts(prompt)
    if not (wanted := _follow_up(parts, prompt)):
        return
    source = candidate_identity(selected[0][1])[0]
    primary = [preview(h) for _, h in selected if candidate_identity(h)[0] == source]
    if not source or len(primary) < 2 or not any(_identifies(s, parts[0]) for s in primary):
        return
    matched = distinctive_terms(prompt)
    covered = distinctive_terms(" ".join(primary))
    for n, (_, old) in enumerate(selected):
        if not n or candidate_identity(old)[0] == source:
            continue
        text = str((old.get("meta") or {}).get("local_evidence_excerpt") or "")
        terms = distinctive_terms(text) & matched
        # Keep any named detail, constraint or number that would disappear.
        if not text or terms - covered:
            continue
        noise = _incidental(text)
        if not noise and (
            len(primary) < 3 or len(terms) > 1 or not terms <= wanted or _ACTION.search(text)
            or terms and sum(_identifies(s, parts[0]) for s in primary) < 2
            or re.search(r"\d|[=<>±≤≥]|\b(?:not|no|never|only|unless|except|failed|without)\b|仅|未|不|无|除外",
                         re.sub(r"\[\d+\]", "", text), re.I)
        ):
            continue
        for i, h in enumerate(hits, 1):
            if i in shown or candidate_identity(h)[0] != source:
                continue
            meta = h.get("meta") or {}
            sentence = _reported_method(str(meta.get("local_evidence_excerpt") or ""), wanted)
            if (sentence and sentence in str(h.get("text") or "")
                    and (not terms or noise or terms <= distinctive_terms(sentence))
                    and not any(sentence.rstrip(".。") in shown_quote for shown_quote in primary)
                    and " ".join(sentence.split()).rstrip(".。") in preview(h)):
                selected[n] = (i, h)
                return
