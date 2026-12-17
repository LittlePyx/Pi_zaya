"""Prevent purely grammatical matches from taking a full-library citation slot."""
from __future__ import annotations

import re

from kb.evidence_coverage import (
    _PLANNED, _REFERENCE_REQUEST, _TABLE_REQUEST, bibliography_fragment, fixed_selection, ranking_body,
)
from kb.evidence_fields import field_value, requested_fields
from kb.evidence_incidental_matches import phase_use_terms, question_list, reports_phase_use
from kb.evidence_questions import QuestionPart, _words, concepts
from kb.evidence_title import TITLE_FIELDS
from kb.excerpt_boundaries import EXPLICIT_IDENTIFIER, numbered_labels
from kb.product_query_policy import candidate_identity

_QUESTION = re.compile(r"\b(?:who|what|which|where|when|why|how|do|does|did|is|are|was|were|can)\b", re.I)
# Regional scores allocate 1.4 per direct term. Two terms allow a
# comparison. A second hit from one source needs independent, strong support.
_PAIR = 2.8
_STRONG = 7.0


def prefer_subject_matches(
    query: str, parts: list[QuestionPart], rows: list[dict], scores: list[list[float]],
    ranked: list[int], limit: int, hints: list[dict[str, float]], generic: frozenset[str],
) -> list[int]:
    """Compare only passages in the existing pool. Never treat a title as an answer."""
    if not _QUESTION.search(query) or EXPLICIT_IDENTIFIER.search(query) or not query.isascii():
        return ranked
    wanted = set().union(*(p.direct for p in parts)) - generic
    if len(wanted) < 2:
        return ranked
    sources = [candidate_identity(r)[0] for r in rows]
    if len(set(sources)) < 2:
        return ranked
    titles: dict[str, set[str]] = {}
    matches: dict[int, set[str]] = {}

    def title(i: int) -> set[str]:
        source = sources[i]
        if source not in titles:
            meta = rows[i].get("meta") or {}
            text = " ".join(str(meta.get(k) or "")[:300] for k in TITLE_FIELDS)
            titles[source] = wanted.intersection(concepts(_words(text)))
        return titles[source]

    def terms(i: int) -> set[str]:
        if i not in matches:
            body = ranking_body(rows[i], query)
            matches[i] = wanted.intersection(concepts(_words(body))) if body and not bibliography_fragment(body) else set()
        return matches[i]

    head = ranked[:limit]
    shared = set()
    seen: dict[str, int] = {}
    for i in head:
        body = str(rows[i].get("text") or "").strip()
        if len(body) >= 160:
            other = seen.setdefault(body, i)
            if sources[other] != sources[i]:
                shared.update((other, i))

    def weak(i: int) -> bool:
        meta = rows[i].get("meta") or {}
        if (meta.get("structured_kind") or title(i) or any(h.get(sources[i], 0) for h in hints)
                or any(terms(i).intersection(p.names) for p in parts)):
            return False
        if i in shared:
            return max(scores[i]) < _STRONG
        return max(scores[i]) < _PAIR and len(terms(i)) < 2

    def relevant(i: int) -> bool:
        return i not in shared and max(scores[i]) >= _PAIR and len(terms(i)) >= 2

    def support(i: int) -> tuple[int, int, float]:
        subject = len(title(i) & terms(i))
        return len(terms(i)) + subject, subject, sum(scores[i])

    # Keep a lone term, a named method or a field match. Identical long
    # blocks in different papers are a weak indicator of either subject.
    noise = [i for i in head if weak(i) and (i in shared or not any(scores[i]) and not terms(i))]

    if weak(ranked[0]):
        choices = [i for i in head if relevant(i) and (not terms(ranked[0]) or support(i)[0] >= 3)]
        if choices:
            leader = max(choices, key=support)
            head.insert(0, head.pop(head.index(leader)))
    if noise:
        # A summary that mentions several topics is not necessarily a better
        # match than the individual answers. Preserve their relative priority.
        extras = []
        pool = (i for i in ranked[limit:] if relevant(i))
        for i in sorted(pool, key=lambda k: (support(k)[0], sum(scores[k])), reverse=True):
            peers = [k for k in head + extras if sources[k] == sources[i]]
            # Only the main topic or a strong second answer can justify
            # another slot from the same paper.
            if any((v >= _STRONG or v == max(scores[i])) and all(scores[k][j] < v for k in peers)
                   for j, v in enumerate(scores[i])):
                extras.append(i)
            if len(extras) == len(noise):
                break
        head = [i for i in head if i not in noise] + extras + noise[:len(noise) - len(extras)]
    # A list of research questions can win BM25 without reporting any
    # result. Replace it only if independent passages from one other
    # paper share specific terms from both questions.
    lead = head[0]
    if (len(parts) == 2 and head == ranked[:limit] and max(scores[lead]) < _STRONG
            and not any(p.names for p in parts) and not fixed_selection(rows[lead])
            and question_list(ranking_body(rows[lead], query), query)):
        choices = []
        for i in ranked[limit:]:
            if (min(scores[i]) < _STRONG or sources[i] == sources[lead] or fixed_selection(rows[i])
                    or any(h.get(sources[lead], 0) > h.get(sources[i], 0) for h in hints)):
                continue
            body = ranking_body(rows[i], query)
            if not body or "?" in body or _PLANNED.search(body):
                continue
            for j in head[1:]:
                if (sources[j] != sources[i] or max(scores[j]) < _STRONG
                        or body == ranking_body(rows[j], query) or fixed_selection(rows[j])):
                    continue
                common = terms(i) & terms(j)
                if all(len(common.intersection(p.direct)) >= 2 for p in parts):
                    choices.append(i)
                    break
        if len({sources[i] for i in choices}) == 1:
            head[0] = max(choices, key=lambda i: min(scores[i]))
    # A short follow-up can match an unrelated list of statistics or times.
    # Only supersede that mention when independent questions point to the
    # same paper and it explicitly reports what was used in this phase.
    if len(parts) >= 3 and head == ranked[:limit]:
        primary = sources[head[0]]
        for j, part in enumerate(parts):
            if not part.conditions or not (asked := phase_use_terms(query, part)) or not 2 <= len(asked) <= 3:
                continue
            old = max(head, key=lambda i: scores[i][j])
            if (not scores[old][j] or sources[old] == primary or title(old) or fixed_selection(rows[old])
                    or max(scores[old]) >= _STRONG or any(h.get(sources[old], 0) for h in hints)
                    or re.search(r"\b(?:use[ds]?|employ(?:ed)?|appl(?:y|ied))\b", ranking_body(rows[old], query), re.I)):
                continue
            owners = {max(head, key=lambda i: scores[i][k]) for k in range(len(parts))
                      if k != j and max(scores[i][k] for i in head) >= _STRONG}
            if len(owners) < 2 or any(sources[i] != primary for i in owners):
                continue
            required = asked | terms(old).difference(*(terms(k) for k in head if sources[k] == primary))
            for i in ranked[limit:]:
                if (sources[i] == primary and max(scores[i]) >= _STRONG and not fixed_selection(rows[i])
                        and required <= terms(i)
                        and reports_phase_use(ranking_body(rows[i], query), asked, part.conditions)):
                    head[head.index(old)] = i
                    break
            if old not in head:
                break
    if head == ranked[:limit]:
        return ranked
    return head + [i for i in ranked if i not in head]


def prefer_named_settings(
    query: str, parts: list[QuestionPart], rows: list[dict], scores: list[list[float]],
    ranked: list[int], limit: int, hints: list[dict[str, float]],
) -> list[int]:
    """Lead with the first named experiment only when both questions have concrete settings in the shortlist."""
    if (len(parts) != 2 or len(hints) != 2 or not parts[0].names or not ranked
            or not all(p.asks_for_value and (p.names or p.context) for p in parts)
            or _REFERENCE_REQUEST.search(query) or EXPLICIT_IDENTIFIER.search(query)
            or numbered_labels(query) or _TABLE_REQUEST.search(query)):
        return ranked
    fields = [requested_fields(p) for p in parts]
    if not all(fields):
        return ranked
    head = ranked[:limit]
    if any(fixed_selection(rows[i]) for i in head):
        return ranked
    sources = {i: candidate_identity(rows[i])[0] for i in head}
    owners = []
    for weights in hints:
        peak = max(weights.values(), default=0)
        if peak < 6 or list(weights.values()).count(peak) != 1:
            return ranked
        owner = max(weights, key=weights.get)
        if not owner or owner not in sources.values() or owner == sources[head[0]]:
            return ranked
        owners.append(owner)
    # A follow-up inherits the first name. Two distinct names need
    # independently identified papers before displacing the original lead.
    shared = parts[0].names == (parts[1].names or parts[1].context)
    if shared != (owners[0] == owners[1]):
        return ranked
    first = head[0]
    for j, owner in enumerate(owners):
        candidates = (i for i in head if sources[i] == owner)
        winner = max(candidates, key=lambda i: sum(scores[i]) if shared else scores[i][j])
        body = ranking_body(rows[winner], query)
        if (scores[winner][j] < _STRONG or _PLANNED.search(body) or bibliography_fragment(body)
                or not all(field_value(frozenset({field}), body) for field in fields[j])):
            return ranked
        if j == 0:
            first = winner
    if shared:
        if sum(scores[first]) <= sum(scores[head[0]]):
            return ranked
    elif scores[first][0] <= scores[head[0]][0]:
        return ranked
    return [first, *(i for i in ranked if i != first)]


def prefer_introduced_subject(
    query: str, parts: list[QuestionPart], rows: list[dict], scores: list[list[float]],
    ranked: list[int], limit: int, hints: list[dict[str, float]],
) -> list[int]:
    """Keep the paper introducing a named subject ahead of generic mentions in other works."""
    name = parts[0].names
    if (len(name) != 1 or any((p.names or p.context) != name for p in parts)
            or _REFERENCE_REQUEST.search(query) or _TABLE_REQUEST.search(query) or numbered_labels(query)
            or EXPLICIT_IDENTIFIER.search(query)
            or re.search(r"\b(?:compare|contrast|versus|vs|other|another|different|across)\b|比较|对比|相比|另一|其他|不同", query, re.I)
            or len(hints[0]) < 2 or max(hints[0].values()) < 10):
        return ranked
    owner = max(hints[0], key=hints[0].get)
    if not owner or any(h.get(owner, 0) < 8 or any(v >= 6 for k, v in h.items() if k != owner) for h in hints):
        return ranked

    head = ranked[:limit]
    if any(fixed_selection(rows[i]) for i in head):
        return ranked
    source = [candidate_identity(row)[0] for row in rows]

    def mentions(i: int) -> bool:
        return any(h.get(source[i], 0) for h in hints) or name[0] in ranking_body(rows[i], query).casefold()

    if source[head[0]] != owner and mentions(head[0]):
        return ranked
    anchors = [i for i in head if source[i] == owner]
    # Each question must already have its best passage from the same
    # paper. A topic match is never allowed to fill a missing answer.
    if not anchors or any(max(scores[i][j] for i in anchors) < max(_STRONG, max(scores[i][j] for i in head))
                          for j in range(len(parts))):
        return ranked
    # Keep explicit mentions in other works, and retain all results in
    # rank order whenever no other passage in the owner has strong support.
    extras = [i for i in ranked[limit:] if source[i] == owner and max(scores[i]) >= _STRONG
              and not fixed_selection(rows[i]) and not _PLANNED.search(ranking_body(rows[i], query))]
    extras.sort(key=lambda i: -sum(scores[i]))
    for pos, old in enumerate(head):
        if not extras:
            break
        if source[old] == owner or mentions(old):
            continue
        if max(scores[extras[0]]) >= max(scores[old]):
            head[pos] = extras.pop(0)
    if head == ranked[:limit]:
        return ranked
    if ranked[0] not in anchors:
        # When switching papers, promote the passage that earned the
        # preference, not the earliest incidental mention of its name.
        best = max(anchors, key=lambda i: sum(scores[i]))
        anchors.remove(best)
        anchors.insert(0, best)
    return anchors + [i for i in head if i not in anchors] + [i for i in ranked if i not in head]
