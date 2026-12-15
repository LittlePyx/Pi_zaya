"""Select monotone page anchors without copying paths that the beam will discard."""
from __future__ import annotations

from bisect import bisect_right
import heapq

# Matched page count, score, last Markdown token index, (physical page, token) path.
_State = tuple[int, float, int, tuple[tuple[int, int], ...]]
_Choice = tuple[int, int, int]


def _advance(
    states: list[_State], choices: list[_Choice], page: int, limit: int, per_count: int,
) -> list[_State]:
    if not choices:
        return states
    # One choice per Markdown index, already sorted by index.
    positions = [index for index, _, _ in choices]
    starts = [bisect_right(positions, state[2]) for state in states]
    size = len(states)
    count = size * (1 + len(choices)) - sum(starts)
    if count <= limit:
        # Below the global threshold, keep *all* states in generation order,
        # including more than per_count paths with the same number of matches.
        return states + [
            (matches + 1, score + rare * 4.0 - offset * 0.4, index, path + ((page, index),))
            for (matches, score, _, path), start in zip(states, starts)
            for index, rare, offset in choices[start:]
        ]

    # Stable ties: every skip precedes every extension. For a given parent,
    # distinct extensions already differ by their last token index.
    buckets: dict[int, list[tuple[float, int, int]]] = {}
    for i, (matches, score, last, _) in enumerate(states):
        buckets.setdefault(matches, []).append((score, -last, -i))
    for matches, bucket in buckets.items():
        if len(bucket) > per_count:
            bucket = buckets[matches] = heapq.nlargest(per_count, bucket)
        heapq.heapify(bucket)

    # Keep addition and subtraction in their original floating-point order.
    weights = [(index, rare * 4.0, offset * 0.4) for index, rare, offset in choices]
    for i, ((matches, score, _, _), start) in enumerate(zip(states, starts), size):
        bucket = buckets.setdefault(matches + 1, [])
        for index, bonus, penalty in weights[start:]:
            value = score + bonus - penalty
            if len(bucket) < per_count:
                heapq.heappush(bucket, (value, -index, -i))
            elif value >= bucket[0][0]:
                heapq.heappushpop(bucket, (value, -index, -i))

    result = []
    for matches in sorted(buckets, reverse=True):
        for score, neg_index, origin in sorted(buckets[matches], reverse=True):
            if -origin < size:
                result.append(states[-origin])
            else:
                path = states[-origin - size][3] + ((page, -neg_index),)
                result.append((matches, score, -neg_index, path))
            if len(result) == limit:
                return result
    return result


def select_page_path(
    candidates: list[list[_Choice]], *, limit: int, per_count: int,
) -> tuple[tuple[int, int], ...]:
    """Select the same path as expanding all monotone extensions and pruning per match count."""
    states: list[_State] = [(0, 0.0, -1, ())]
    for page, choices in enumerate(candidates[1:], 2):
        states = _advance(states, choices, page, limit, per_count)
    return max(states, key=lambda s: (s[0], s[1], -s[2]))[3]
