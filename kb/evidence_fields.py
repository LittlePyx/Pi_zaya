"""Local cues for requested settings. Every cue must occur in the supplied passage."""
from __future__ import annotations

import re

from kb.evidence_questions import QuestionPart

_EXPERIMENT_PAIRS = {
    "learning": r"\b(?:learning[ -]rate|lr)\b|学习率",
    "batch": r"\b(?:mini[ -]?)?batch(?:[ -]size)?\b|批量|批次",
    "momentum": r"\bmomentum\b|动量",
    "decay": r"\b(?:weight[ -]decay|wd)\b|权重衰减",
    "warmup": r"\bwarm[ -]?up\b|预热",
    "kernel": r"\bkernel(?:[ -]size)?s?\b|卷积核",
    "epoch": r"\bepochs?\b|训练轮数",
    "iteration": r"\b(?:iterations?|steps?)\b|迭代|步数",
}
_FIELDS = {key: re.compile(pattern, re.I) for key, pattern in _EXPERIMENT_PAIRS.items()}
_NEAR_VALUE = re.compile(r"(?:^|(?<=[\s,:(=±]))[+\-−]?\d+(?:[.,]\d+)*(?:\s*[%×±]|[kKMG]?\b)")
_BATCH_STEPS = re.compile(r"\b\d[\d,]*(?:\s*[kKM])?\s+(?:steps?|iterations?|epochs?)\b", re.I)
_NAMED_SET = re.compile(r"(?<![\w-])([A-Z][a-zA-Z0-9-]+)\s+(?:data\s?set|Data\s?[Ss]et|cohort)\b")
_PERCENT = re.compile(r"\d+(?:\.\d+)?\s*%")
_UNIT = re.compile(r"\d\s*(?:[kKmMuμnG]?(?:Hz|s|pc|m|W)|dB|fps|°[CF])\b")
_CROSS = re.compile(r"\d+\s*[×x]\s*\d+")
_COUNT_CONTRAST = re.compile(r"\b(?:twice|double[sd]?|half|additional|extra|fewer|more)\b|[增减]少|[倍半]", re.I)
_ALTERNATIVE = re.compile(r"\b(?:but|while|versus|whereas|instead|contrast)\b|而|但是|反之", re.I)


def dataset_names(text: str) -> set[str]:
    return {m[1] for m in _NAMED_SET.finditer(text)
            if m[1].lower() not in {"the", "on", "each", "this", "that", "our", "test", "training", "validation"}}


def requested_fields(part: QuestionPart) -> frozenset[str]:
    return frozenset(k for k in _FIELDS if k in part.keywords or (k == "iteration" and "step" in part.keywords))


def parameter_support(fields: frozenset[str], region: str) -> int:
    """Count distinct requested quantities near a value. This is not a value parser."""
    count = 0
    for key in fields:
        for match in _FIELDS[key].finditer(region):
            before = region[max(0, match.start()-14):match.start()]
            after = region[match.end():match.end()+32]
            if _NEAR_VALUE.search(after) or (key in {"warmup", "epoch", "iteration"} and _NEAR_VALUE.search(before)):
                count += 1
                break
    return count


def detail_bonus(part: QuestionPart, common: frozenset[str], region: str) -> int:
    """Give locality and distinguishing actions more weight than a repeated model name."""
    score = 0
    if "dataset" in common:
        score += 2 * min(2, len(dataset_names(region)))
    if "corpus" in common and "pretraining" in common:
        score += 3
    if {"pretraining", "finetuning"} <= part.conditions and "batch" in common and _BATCH_STEPS.search(region):
        score += 3
    if "random" in common and _PERCENT.search(region):
        score += 3
    if "saturation" in common and ("kernel" in common or _CROSS.search(region)):
        score += 4
    if "improvement" in part.keywords and len(common) >= 2 and _PERCENT.search(region):
        score += 3
    if len(common) >= 2 and common & {"peak", "maximum", "minimum", "improvement", "gain", "advantage"} and _UNIT.search(region):
        score += 3
    if "alternate" in common and len(common) >= 2:
        score += 3
    if common & {"illumination", "light"} and len(_UNIT.findall(region)) >= 2:
        score += 4
    if "measurement" in part.keywords or "measure" in part.keywords:
        if ("measure" in common and _COUNT_CONTRAST.search(region)
                and ({"positive", "negative", "require"} & common or "additional" in part.keywords)):
            score += 3
    if "optimized" in common and _NEAR_VALUE.search(region):
        score += 2
    if "warmup" in common and "decay" in common:
        score += 3
    if "merge" in common and "feature" in common and _CROSS.search(region):
        score += 3
    if "removal" in part.keywords and common.intersection({"subtracted", "mitigate", "mitigation"}):
        score += 2
    if "cyclic" in common and "shift" in common:
        score += 2
    if "moment" in common and "correction" in common and re.search(r"=|←|→", region):
        score += 3
    if part.conditions & {"rated", "actual"} and _ALTERNATIVE.search(region) and len(_UNIT.findall(region)) > 1:
        score += 3
    return score
