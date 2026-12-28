"""Cross-language constraints local to one question and one source sentence."""
from __future__ import annotations

import re

from kb.evidence_excerpt_cues import _REFERENCE
from kb.render_computation_cache import memoize_render_computation

_METRICS = (
    ("峰值信噪比", "PSNR"), ("结构相似度", "SSIM"), ("交并比", "IoU"),
    ("均方根误差", "RMSE"), ("平均绝对误差", "MAE"), ("均方误差", "MSE"),
)
_METRIC = re.compile(r"(?<![A-Za-z0-9])(?:PSNR|SSIM|IoU|RMSE|MSE|MAE|LPIPS|FID|mAP|NIQE|LOE|AUC|F1)(?![A-Za-z0-9])", re.I)
_CHANGE = re.compile(r"变差|恶化|劣化")
_DIRECTION = re.compile(r"高还是低|更高还是更低|大还是小|更大还是更小")
_SUBSTITUTION = re.compile(r"用(?:什么|哪).{0,18}(?:替代|代替|取代|替换)")
_SUBSTITUTE = re.compile(r"\b(?:instead of|in place of|replace[sd]?|substitut\w*)\b", re.I)
_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?![A-Za-z0-9_])")
_OPERATIONS = (
    ("重新采样|重采样", r"\bre-?sampl\w*"), ("更新", r"\bupdat\w*"),
    ("剔除|去除|移除", r"\b(?:discard|remov|filter|reject)\w*"),
    ("合并|融合", r"\b(?:merg|combin|fus)\w*"),
    ("保留|筛选", r"\b(?:keep|kept|select|retain)\w*"),
)


@memoize_render_computation
def requested_metrics(prompt: str) -> frozenset[str]:
    explicit = {m.casefold() for m in _METRIC.findall(prompt)}
    return frozenset(explicit | {term.casefold() for zh, term in _METRICS if zh in prompt})


def result_matches(prompt: str, sentence: str) -> bool:
    """Never borrow a metric, direction, or requested pair of settings from a neighbor."""
    if not requested_metrics(prompt).issubset(m.casefold() for m in _METRIC.findall(sentence)):
        return False
    if _CHANGE.search(prompt) and not re.search(r"\b(?:degrad|worsen)\w*", sentence, re.I):
        return False
    if _DIRECTION.search(prompt) and not re.search(r"\b(?:smaller|larger|higher|lower)\b.+\bthan\b", sentence, re.I):
        return False
    if "线性" in prompt and "非线性" not in prompt and not re.search(r"\blinear\b", sentence, re.I):
        return False
    if "第几步" in prompt and not re.search(r"\b\d+\s+steps?\b", sentence, re.I):
        return False
    # Consume ordered, whole numbers. A kernel change from 5 to 9 cannot
    # answer a question about the next step from 9 to 11.
    values = _NUMBER.findall(prompt)
    if values:
        remaining = iter(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?!\d)", _REFERENCE.sub(" ", sentence)))
        if not all(n in remaining for n in values):
            return False
    return True


def paired_readout(prompt: str, sentence: str) -> int:
    """Recognize a measured pair, distinct from a single metric plus a table number."""
    if "分别" not in prompt:
        return 0
    metrics = requested_metrics(prompt)
    if len(metrics) != 2 or not re.search("达到|分别为|分别是多少", prompt):
        return 0
    names = list(_METRIC.finditer(sentence))
    if len(names) != 2 or {m[0].lower() for m in names} != metrics:
        return -1
    if re.search(r"\b(?:or|only|respectively for|versus)\b", sentence, re.I):
        return -1
    left, right = names
    unit = r"(?<![\w.])\d+(?:\.\d+)?(?:\s*(?:dB|%))?(?!\w|\.\d)"
    if re.search(r"\b(?:without|unless|not|might|may|could)\b", sentence, re.I):
        return -1
    first = sentence[left.end():right.start()]
    last = sentence[right.end():]
    # Both metrics may precede the two values or be interleaved with them.
    if (re.fullmatch(r"\s*(?:and|,|/)\s*", first, re.I)
            and re.match(r"\s*(?:(?:scores?|values?) )?(?:of|to|are|reach|were|=)\s+" + unit
                         + r"\s*(?:and|,|/)\s*" + unit, last, re.I)):
        return 3
    reading = r"\s*(?:of|to|is|was|=|:)\s*" + unit
    if re.match(reading, first, re.I) and re.match(reading, last, re.I):
        return 3
    return -1


def qualified_result(prompt: str, sentence: str) -> bool:
    """A bounded exception must answer an explicit question about that exception."""
    if not sentence.endswith(".") or re.search(r"\b(?:no|unlikely|hardly|unreported|unavailable)\b|n['’]t\b", sentence, re.I):
        return False
    if "数据集" in prompt and re.search("没有改善|未改善|没有提升|未提升|例外", prompt):
        match = re.search(r"\ball (?:the )?(?:tested |test |evaluation )?datasets? except (?:for )?(?:the )?"
                          r"([A-Za-z][\w-]*)(?: \[\d+\])?(?: dataset)?\.$", sentence, re.I)
        return bool(match and re.search(r"\bimprov\w*\b", sentence[:match.start()], re.I)
                    and match[1].casefold() not in {"one", "a", "that", "this"})
    if not requested_metrics(prompt):
        return False
    if re.search("计算成本|计算开销|运行时间|推理时间", prompt):
        match = re.search(r"\bwithout (?:significantly )?(?:increasing|adding|raising)\b", sentence, re.I)
        if not match or not re.search(r"\b(?:improv\w*|gain\w*|outperform\w*)\b", sentence[:match.start()], re.I):
            return False
        suffix = sentence[match.end():]
        prefix = sentence[:match.start()]
        checks = (
            ("计算成本|计算开销", r"\bcomput\w* (?:cost|overhead)\b", suffix),
            ("运行时间|推理时间", r"\b(?:run[ -]?time|inference time)\b", suffix),
            ("翻转", r"\bflip\w*", prefix), ("转置", r"\btranspos\w*", prefix),
        )
        return all(re.search(en, context, re.I) for zh, en, context in checks if re.search(zh, prompt))
    # Both sides of the ablation, including the removed operation, are visible.
    return bool("集成" in prompt and re.search(r"\bwith ensemble\b.+\bwithout ensemble\b", sentence, re.I))


def method_relation(prompt: str, sentence: str) -> int:
    """Confirm both an explicit operation and its object, without adding terms to retrieval."""
    if "分别" in prompt:
        pair = paired_readout(prompt, sentence)
        if pair:
            return pair
    if _SUBSTITUTION.search(prompt):
        link = _SUBSTITUTE.search(sentence)
        if not link or re.search(r"[\n•●◆]", sentence):
            return -1
        # "X instead of noise" and "noise instead of X" are inverses.
        # For active replacement the displaced object precedes "with".
        if "噪声" in prompt:
            after = sentence[link.end():]
            if link[0].lower().startswith("substitut"):
                after = after.partition(" for ")[2]
            after = re.split(r"\b(?:by|with)\b|[,;]", after, maxsplit=1, flags=re.I)[0]
            if not re.search(r"\bnoise\b", after, re.I):
                return -1
        return 1
    if re.search("优化算法|求解器|求解算法", prompt):
        if (re.search(r"\b(?:design|develop|propos|introduc)\w*\b", sentence, re.I)
                and re.search(r"\b(?:algorithm|solver|optimi[sz]ation)\b", sentence, re.I)):
            return 2
        return -1
    # Preserve the roles in a two-part operation. A block listing both
    # branches or reporting a metric cannot supply the missing verb.
    if "编码器" in prompt and "解码器" in prompt and re.search("融合|连接", prompt):
        if (re.search(r"\bencoder\w*\b", sentence, re.I) and re.search(r"\bdecoder\w*\b", sentence, re.I)
                and re.search(r"\b(?:fus\w*|connect\w*|concatenat\w*|combin\w*|merg\w*)\b", sentence, re.I)
                and ("特征" not in prompt or re.search(r"\bfeatures?\b", sentence, re.I))):
            return 2
        return -1
    if "逆扩散" in prompt or "反向扩散" in prompt:
        if not re.search(r"\brevers\w*(?: the)? diffusion\b", sentence, re.I):
            return -1
        return 2
    if re.search("键.*查询|查询.*键", prompt) and re.search("聚类|聚到|分组", prompt):
        if (re.search(r"\b(?:group|cluster)\w*\b", sentence, re.I)
                and re.search(r"\bkeys?\b", sentence, re.I)
                and re.search(r"\bquer(?:y|ies)\b", sentence, re.I)):
            return 4
        return -1
    if re.search("排名第二|第二名是|第二好", prompt):
        return 2 if re.search(r"\b(?:second[ -]best|runner[ -]up|ranks? second)\b", sentence, re.I) else -1
    if "阈值" in prompt:
        operations = [en for zh, en in _OPERATIONS if re.search(zh, prompt)]
        if not operations:
            return 0
        if (re.search(r"\b(?:when|once|whenever)\b", sentence, re.I)
                and re.search(r"\b(?:above|below|exceeds?|(?:larger|smaller|less|greater) than)\b", sentence, re.I)
                and re.search(r"\bthreshold\b", sentence, re.I)
                and all(re.search(op, sentence, re.I) for op in operations)
                and ("判别器" not in prompt or re.search(r"\bdiscriminator\b", sentence, re.I))):
            return 4
        return -1
    return 0
