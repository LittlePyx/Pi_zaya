"""Bounded tie-breaking for compound questions within an existing candidate pool."""
from __future__ import annotations

import re
from collections.abc import Callable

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
