"""Bound a series of explicitly numbered stages to consecutive source sentences."""
from __future__ import annotations

import re

MAX_STAGE_PREVIEW = 640
_WORDS = ("first", "second", "third", "fourth", "fifth", "sixth")
_ZH = "一二三四五六"
_ORDINAL = dict(zip(_WORDS, range(1, 7))) | dict(zip(_ZH, range(1, 7)))
_STAGE = re.compile(
    r"\b(first|second|third|fourth|fifth|sixth)\s+(?:phase|stage)\b"
    r"|\b(?:phase|stage)\s+([1-9])\b(?!\.\d)"
    r"|第\s*([一二三四五六1-9])\s*(?:个)?阶段", re.I,
)


def stage_numbers(text: str) -> tuple[int, ...]:
    values = (next(v for v in m.groups() if v).lower() for m in _STAGE.finditer(text))
    return tuple(int(v) if v.isdigit() else _ORDINAL[v] for v in values)


def stage_series(sentences: list[str]) -> tuple[int, ...]:
    """Require one leading stage label and an actual value inside each sentence."""
    if len(sentences) not in (2, 3):
        return ()
    stages = []
    for sentence in sentences:
        match = _STAGE.search(sentence)
        if not match or match.start() > 18 or not re.search(r"\d", sentence[match.end():]):
            return ()
        position, *others = stage_numbers(sentence)
        if others or (stages and position != stages[-1] + 1):
            return ()
        stages.append(position)
    return tuple(stages)
