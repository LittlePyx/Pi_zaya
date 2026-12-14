"""Conservative subject checks for literal polarity review and premise corrections."""
from __future__ import annotations

import re
from functools import lru_cache


_KINDS = {
    "系统": "system", "方法": "method", "算法": "algorithm", "设备": "device", "装置": "device",
    "模型": "model", "探测器": "detector", "相机": "camera", "传感器": "sensor",
    "实验": "experiment", "样品": "sample", "样本": "sample", "组": "group", "网络": "network",
}
_KIND = re.compile("|".join(_KINDS) + r"|\b(?:" + "|".join(sorted(set(_KINDS.values()))) + r")\b", re.I)
_ACTION = re.compile(
    r"\b(?:does|did|do|is|was|are|were|can|cannot|operates?|works?|ran|requires?|needs?|"
    r"us(?:e|es|ed|ing)|without|applies|performs?|relies|(?:increas|decreas|improv|reduc|rais|enhanc)(?:e|es|ed|ing)|"
    r"filters?|stores?|retains?|remembers?|discards?|trains?|freezes?)\b"
    r"|没有|并不|不|未|采用|使用|包含|进行|经过|通过|利用|依赖|需要|要求|提高|提升|降低|减少|增加|增强|训练|冻结|过滤|存储",
    re.I,
)
_LABEL = re.compile(r"^(?:[a-z]\d*|\d+[a-z]?|[a-z][\w-]*\d[\w-]*|alpha|beta|gamma|delta|[甲乙丙丁])$", re.I)
_BASELINE = re.compile(r"\b(?:baseline|control|previous|prior|conventional|traditional|earlier)\b|基线|对照|传统|既有|先前", re.I)
_CONDITION = re.compile(
    r"\b(?:when|if|unless|only|during|under|except|until|at|before|after|above|below|may|might|can|could|would|"
    r"sometimes|possibly|usually|compared|versus|unlike|whereas|while|but|instead|either|neither|nor)\b"
    r"|在.{1,20}?(?:下|时|中)|如果|当|除非|条件|可能|仅|相比|但是|而非|并非|[;；]",
    re.I,
)


@lru_cache(maxsize=512)
def _subject(text: str) -> tuple[str, str]:
    head = _ACTION.split(text, maxsplit=1)[0].strip(" ，,。.")
    match = _KIND.search(head)
    kind = ""
    if match:
        kind = _KINDS.get(match[0], match[0].lower())
        before, after = head[:match.start()].strip(), head[match.end():].strip()
        if after and _LABEL.fullmatch(after):
            return kind, after.casefold()
        if before and _LABEL.fullmatch(before) and (match[0] in _KINDS or before.lower() != "a"):
            return kind, before.casefold()
    if _BASELINE.search(head):
        return kind, "baseline"
    # Preserve named systems even when their names contain no noun or number.
    names = re.findall(r"(?<![a-zA-Z0-9])[A-Za-z][A-Za-z0-9_-]*[A-Z0-9][A-Za-z0-9_-]*(?![a-zA-Z0-9])", head)
    if names:
        return kind, " ".join(n.casefold() for n in names)
    if match and after and after.lower() not in {"to", "that", "which", "not", "not only"}:
        return kind, after.casefold()
    return kind, ""


def subject_compatible(claim: str, sentence: str, *, strict: bool = False) -> bool:
    """Named experiments must agree. Automatic refutation also requires a shared head noun."""
    left, a = _subject(claim)
    right, b = _subject(sentence)
    if a != b:
        # An unnamed follow-up clause can still flag a risky claim for review.
        # Only a fully aligned subject can trigger the automatic correction.
        if strict or (a and b) or (a and left) or (b and right) or "baseline" in (a, b):
            return False
    if strict:
        if not (left or a) or left != right or _CONDITION.search(claim) or _CONDITION.search(sentence):
            return False
        if re.search(r"\b(?:in|on|with)\s+(?:the\s+)?(?:presence|absence|low|high|bright|dark|training|testing)\b", sentence, re.I):
            return False
        if re.search(r"\d", _ACTION.split(claim, maxsplit=1)[-1] + _ACTION.split(sentence, maxsplit=1)[-1]):
            return False
    return True
