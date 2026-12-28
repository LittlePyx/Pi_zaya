"""Choose a stable four-citation set from the actual rendered sentences."""
from __future__ import annotations

import re
from collections.abc import Iterable
from itertools import combinations
from typing import Callable

from kb.evidence_excerpt_cues import excerpt_cues, fixed_selection
from kb.evidence_questions import _MEASUREMENT, complete_questions
from kb.excerpt_boundaries import ELLIPSIS, MAX_PREVIEW, SENTENCE_SPLIT, displayed_excerpt, numbered_labels, single_page
from kb.product_query_policy import candidate_identity
from kb.question_display_coverage import _QUALIFIER, _answer

from .question_sentences import _preceding, _sentences, _supports, publication_header


def visible_scores(parts, hit: dict, visible: str) -> list[float]:
    """Verify the quoted sentence in the original block, including any elisions."""
    scores = [0.0] * len(parts)
    meta = hit["meta"]
    if not parts or meta.get("excerpt_left_clipped") or meta.get("excerpt_right_clipped"):
        return scores
    text = str(hit.get("text") or "")[:6000]
    if ELLIPSIS in visible:
        raw = str(meta.get("local_evidence_excerpt") or "")
        if raw not in text or not displayed_excerpt(raw, meta):
            return scores
        visible = visible.replace(ELLIPSIS, "\n\n")
    shown = {" ".join(piece.split()).rstrip(".") for piece in SENTENCE_SPLIT.split(visible)}
    for s, span in _sentences(text, allow_qualified=True):
        if " ".join(s.split()).rstrip(".") not in shown:
            continue
        for j, (part, cue) in enumerate(zip(parts, excerpt_cues(parts, s))):
            value = _supports(part, s, cue, _preceding(text, span))
            if value >= 4:
                scores[j] = max(scores[j], value)
    return scores


def direct_excerpt(query: str, hit: dict, others: Iterable[dict] = ()) -> bool:
    """Use the same evidence threshold before a companion competes for a slot."""
    meta = hit.get("meta") or {}
    raw = str(meta.get("local_evidence_excerpt") or "")
    if not raw or not single_page(meta) or raw not in str(hit.get("text") or ""):
        return False
    # Do not lock a list or a long paragraph just because one line matched.
    # The last equally strong answer must survive successive replacements.
    if len(raw) > MAX_PREVIEW or re.search("[•●◆]", raw):
        return False
    parts = complete_questions(query)
    scores = visible_scores(parts, hit, displayed_excerpt(raw, meta) or raw)
    missing = {j for j, value in enumerate(scores) if value}
    for other in others:
        if not missing:
            break
        peer = other.get("meta") or {}
        quote = str(peer.get("local_evidence_excerpt") or "")
        if (not quote or peer.get("source_path") != meta.get("source_path") or not single_page(peer)
                or quote not in str(other.get("text") or "")):
            continue
        support = visible_scores(parts, other, displayed_excerpt(quote, peer) or quote)
        missing = {j for j in missing if support[j] < scores[j]}
    return bool(missing)


def _eligible_blocks(hits: list[dict]) -> bool:
    """A verified same-block companion is ordinary evidence, not a user selection."""
    for i, hit in enumerate(hits):
        meta = hit.get("meta") or {}
        if not single_page(meta):
            return False
        if not fixed_selection(hit):
            continue
        parent = meta.get("local_companion_of")
        if type(parent) is not int or not 1 <= parent <= len(hits) or parent == i + 1:
            return False
        base = hits[parent - 1]
        raw = meta.get("local_evidence_excerpt")
        if (fixed_selection(base) or fixed_selection({"meta": {**meta, "local_companion_of": None}})
                or candidate_identity(base) != candidate_identity(hit)
                or meta["page_start"] != base["meta"].get("page_start")
                or not raw or hit.get("text") != base.get("text") or raw not in str(hit.get("text") or "")):
            return False
    return True


def _restore_whole(selected, ids, hits, quotes, scores):
    """A chunk boundary can leave only the tail of an answer in the selected four."""
    if any(h["meta"].get("local_companion_of") for h in hits):
        return selected
    for pos, i in enumerate(ids):
        fragment = quotes[i].strip().rstrip(".")
        if len(fragment) < 48 or any(scores[i]) or ELLIPSIS in fragment:
            continue
        page = hits[i]["meta"]["page_start"]
        choices = [j for j, full in enumerate(quotes) if j not in ids and any(scores[j])
                   and hits[j]["meta"]["page_start"] == page and ELLIPSIS not in full
                   and len(full.rstrip(".")) > len(fragment)
                   and full.rstrip(".").endswith(" " + fragment)]
        if len(choices) == 1:
            j = choices[0]
            selected = selected.copy()
            selected[pos] = (j + 1, hits[j])
            ids[pos] = j
    return selected


def allocate_displays(
    query: str, hits: list[dict], selected: list[tuple[int, dict]], preview: Callable[[dict], str],
) -> list[tuple[int, dict]]:
    """Fill missing answers before considering a stronger statement in place of a caption."""
    if len(selected) != 4 or not 4 < len(hits) <= 6:
        return selected
    parts = complete_questions(query)
    if (not parts or numbered_labels(query) or re.search("原文|引用编号|参考文献", query)
            or not _eligible_blocks(hits)):
        return selected
    keys = [candidate_identity(h) for h in hits]
    if not keys[0][0] or len({k[0] for k in keys}) != 1 or any(not k[1] for k in keys):
        return selected

    # The caller numbers the original results from one. Selection views
    # may contain only a focus sentence, so use the full rendered hits.
    ids = [i - 1 for i, _ in selected]
    if len(set(ids)) != len(ids) or not set(ids) <= set(range(len(hits))):
        return selected
    quotes = [preview(h) for h in hits]
    rows = [excerpt_cues(parts, s) for s in quotes]
    scores = [visible_scores(parts, h, quote) for h, quote in zip(hits, quotes)]

    def coverage(indices):
        return tuple(max(scores[i][j] for i in indices) for j in range(3))

    selected = _restore_whole(selected, ids, hits, quotes, scores)
    prior = coverage(ids)
    if all(prior) or not any(any(scores[i]) for i in range(len(hits)) if i not in ids):
        return selected
    locked = {ids[0]}
    for i in ids[1:]:
        if (publication_header(quotes[i]) and not any(scores[i]) and not any(c.value for c in rows[i])
                and not _MEASUREMENT.search(quotes[i]) and not _QUALIFIER.search(quotes[i])):
            continue
        if (any(scores[i]) or _MEASUREMENT.search(quotes[i]) or _QUALIFIER.search(quotes[i])
                or any(c.value or (p.numeric and c.number and c.score >= 2) or _answer(p, c, hits[i])
                       for p, c in zip(parts, rows[i]))):
            locked.add(i)
    # An unbound grid is useful as context, but must not displace the
    # sole answer when three distinct questions can all be covered.
    grids = {i for i in ids[1:] if i in locked and not any(scores[i])
             and not any(c.value for c in rows[i]) and not _QUALIFIER.search(quotes[i])
             and re.search(r"[↑↓]", quotes[i]) and not _MEASUREMENT.search(quotes[i])}
    locked -= grids
    if len(locked) == 4:
        return selected
    companions = {i: h["meta"]["local_companion_of"] - 1 for i, h in enumerate(hits)
                  if h["meta"].get("local_companion_of")}
    best, choice = None, None
    for group in combinations(range(len(hits)), 4):
        if not locked.issubset(group):
            continue
        added = set(group).difference(ids)
        gain = coverage(group)
        if not grids.issubset(group) and not all(gain):
            continue
        if companions:
            # Never split a pair by dropping its primary context. Only a
            # redundant companion may give way to full three-answer coverage.
            removed = set(ids).difference(group)
            if (not all(gain) or not removed <= companions.keys() or added & companions.keys()
                    or any(companions[i] not in group or not any(scores[companions[i]]) for i in removed)):
                continue
        covered = sum(new > 0 and not old for old, new in zip(prior, gain))
        # Replace a generic caption only when a stronger answer covers the
        # same signals. Ordinary background cannot justify a sideways swap.
        captions = all(re.match(r"^(?:fig(?:ure)?\.?)\s*\d", quotes[i], re.I)
                       for i in set(ids).difference(group))
        improved = sum(new > old for old, new in zip(prior, gain))
        if (not added or any(not any(scores[i]) for i in added)
                or (covered < len(added) and not (captions and improved >= len(added)))):
            continue
        if any(c.score >= 2 and not any(rows[k][j].score >= c.score or scores[k][j] for k in group)
               for i in set(ids).difference(group) for j, c in enumerate(rows[i])):
            continue
        order = (-covered, len(added), -sum(gain), tuple(sorted(keys[i] for i in added)))
        if best is None or order < best:
            best, choice = order, group
    if choice is None:
        return selected
    remaining = iter(sorted(set(choice).difference(ids), key=keys.__getitem__))
    visible = [i if i in choice else next(remaining) for i in ids]
    return [(i + 1, hits[i]) for i in visible]
