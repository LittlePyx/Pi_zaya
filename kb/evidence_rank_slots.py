"""Bounded tie-breaking for compound questions within an existing candidate pool."""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from decimal import Decimal

from kb.excerpt_boundaries import BLOCK_BOUNDARY, MAX_PREVIEW, SENTENCE_SPLIT, single_page
from kb.retrieval_source_scope import source_path_key


def basket_slots(groups: list[list[dict]], limit: int) -> dict[str, tuple[int, int]]:
    """Reflect the round-robin allocation, including aliases of the same paper."""
    if not 1 < len(groups) < limit:
        return {}
    share, extra = divmod(limit, len(groups))
    return {
        source_path_key(path): (i, share + int(i < extra))
        for i, rows in enumerate(groups)
        for path in {row["meta"]["source_path"] for row in rows}
    }


def balance_leaders(
    leaders: dict[int, int], sources: dict[int, str], slots: dict[str, tuple[int, int]],
) -> list[int]:
    """Protect the original lead and earlier subquestions. Break a tie at the last available slot."""
    order = [0, *(i for i in leaders if i != 0)]
    if not slots:
        return order
    positions: dict[tuple[int, int], list[int]] = {}
    for pos, rank in enumerate(order):
        bucket = slots.get(sources.get(rank, ""))
        if bucket:
            positions.setdefault(bucket, []).append(pos)
    for (_, cap), group in positions.items():
        if len(group) <= cap or group[cap - 1] == 0:
            continue
        last = group[cap - 1]
        best = max(group[cap - 1:], key=lambda pos: leaders[order[pos]])
        order[last], order[best] = order[best], order[last]
    return order


_OWNER = re.compile(r"\b[A-Z][\w-]+['’]s\b")
_NEXT_OWNER = re.compile(r",?\s+and\s+(?=[A-Z][\w-]+['’]s\b)")


def coordinated_topics(parts: list[str], tokenize: Callable[[str], list[str]]) -> list[list[str]]:
    """Preserve the second subject in comparisons such as 'Aster's sensor and Orbit's frame rate'."""
    topics = []
    for part in parts:
        if len(_OWNER.findall(part)) < 2:
            continue
        for clause in _NEXT_OWNER.split(part)[1:]:
            words = tokenize(clause)
            if len(words) >= 3:
                topics.append(words)
    return topics[:4]


def first_subject_passage(
    part: str, tokenize: Callable[[str], list[str]], evidence: dict[int, tuple[str, set[str]]],
    selected: list[int],
) -> int | None:
    """Use the best original rank in the same candidate pool as the second subject."""
    first = _NEXT_OWNER.split(part, maxsplit=1)[0]
    owner = _OWNER.search(first)
    if not owner:
        return None
    name = set(tokenize(owner[0]))
    terms = set(tokenize(first[owner.end():])) - name
    if not name or len(terms) < 2:
        return None
    papers = {key for key, overlap in evidence.values() if name <= overlap and terms & overlap}
    if len(papers) != 1:
        return None
    return next((rank for rank, (key, words) in evidence.items()
                 if rank not in selected and key in papers and len(terms & words) >= 2), None)


_RATING = re.compile(r"\b(?:nominal|rated|peak|maximum|up to)\b|标称|额定|最高|峰值", re.I)
_OPERATION = re.compile(r"\b(?:actual|measured|observed|operat(?:ed|ing)|experiment)\b|实际|实测|运行", re.I)
_VALUE_UNIT = re.compile(r"(?<![a-zA-Z0-9.,])(\d+(?:,\d{3})*(?:\.\d+)?)\s*([a-zA-Zμµ]+|[%℃])")
_DEVICE = re.compile(r"(?<![a-zA-Z0-9])[A-Z][A-Z0-9]{1,9}(?![a-zA-Z0-9])")
_REFERENCES = re.compile(r"(?im)^[ \t]*(?:references|bibliography|参考文献)[ \t]*$")


def paired_measurement_subjects(text: str, measures: Sequence[re.Pattern]) -> set[str]:
    """Both conditions and readings must refer to the same named device in one sentence."""
    prose = _REFERENCES.split(text, maxsplit=1)[0]
    for sentence in SENTENCE_SPLIT.split(prose):
        if len(sentence) > MAX_PREVIEW or BLOCK_BOUNDARY.search(sentence):
            continue
        values = [m for m in _VALUE_UNIT.finditer(sentence) if any(p.search(m[0]) for p in measures)]
        if len(values) != 2:
            continue
        a, b = values
        if a[2] != b[2] or Decimal(a[1].replace(",", "")) == Decimal(b[1].replace(",", "")):
            continue
        left, right = sentence[:a.start()], sentence[a.end():b.start()]
        if ((_RATING.search(left) and _OPERATION.search(right))
                or (_OPERATION.search(left) and _RATING.search(right))):
            common = set(_DEVICE.findall(left)) & set(_DEVICE.findall(right))
            if common:
                return {label.casefold() for label in common}
    return set()


def paired_setting_slot(
    words: list[str], measures: list[re.Pattern], evidence: dict[int, tuple[str, set[str]]],
    hits: list[dict], selected: list[int],
) -> tuple[int, int] | None:
    """Use a spare slot before a device description from an already selected paper."""
    requested = " ".join(words)
    if not measures or not _RATING.search(requested) or not _OPERATION.search(requested):
        return None
    for rank, (paper, terms) in evidence.items():
        if rank in selected or not single_page(hits[rank].get("meta") or {}):
            continue
        shared = terms.intersection(words)
        eligible = [(pos, evidence[i][1] & shared) for pos, i in enumerate(selected)
                    if pos and i in evidence and evidence[i][0] == paper]
        if not eligible:
            continue
        subjects = paired_measurement_subjects(str(hits[rank].get("text") or "")[:6000], measures)
        for pos, overlap in eligible:
            if subjects & overlap:
                return pos, rank
    return None
