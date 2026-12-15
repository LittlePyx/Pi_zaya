"""Small, local salience signals for methods in an already selected study."""
from __future__ import annotations

import re
from dataclasses import dataclass

from kb.evidence_fields import dataset_names, requested_fields
from kb.evidence_questions import DIMENSIONS, QuestionPart, question_parts

_REPORT = re.compile(
    r"\b(?:we|our)\b[^.!?;\n]{0,72}\b(?:use[ds]?|adopt\w*|collect\w*|build|built|report\w*|assess\w*|"
    r"evaluat\w*|consider\w*|find|found|achiev\w*|observ\w*|apply|applied|train\w*|choose|chose|chosen|test\w*|"
    r"compar\w*|perform\w*|conduct\w*|construct\w*|obtain\w*|include\w*|employ\w*|select\w*|create\w*|"
    r"implement\w*|present\w*|propos\w*|develop\w*|introduce\w*)\b"
    r"|(?:我们|本研究|本文)[^。？！；\n]{0,24}(?:使用|采用|构建|评估|比较|收集|报告|选择|提出|观察|发现)", re.I,
)
_CORPUS = re.compile(r"\b(?:data\s*sets?|corpus|corpora|training data|test set|data collection)\b|数据集|语料库", re.I)
_SPLIT = re.compile(r"\b(?:train(?:ing)?|test(?:ing)?|validation|dev(?:elopment)?)\b|训练|验证|测试", re.I)
_COUNT = re.compile(r"\b(?:[1-9]\d*(?:[.,]\d+)*\s*(?:[kKmM]|million|thousand)|[1-9]\d{2,})\b|\d+[\s万]*(?:个|名|张|例)")
_ITEMS = re.compile(
    r"\b(?:pairs|words|sentences|images|samples|documents|examples|instances|questions|articles|"
    r"measurements|observations|participants|patients|frames|subjects|tweets|tokens|reviews|messages)\b"
    r"|图像|样本|患者|受试者|观测|数据点|文档|句子|单词|词元", re.I,
)
_METRIC = re.compile(r"\b(?:accuracy|AUC|ROC|F[- ]?1|precision|recall|hit rate|BLEU|ROUGE|perplexity|"
                     r"correlation|(?-i:MAP)|NDCG|RMSE|MSE|error rate|IoU|PSNR|SSIM)\b|准确率|召回率|精确率|误差率", re.I)
_MEASURE = re.compile(r"\b(?:metrics?|evaluation measures?|evaluation criteria)\b|评估指标|评价指标", re.I)
_RESULT = re.compile(
    r"\b(?:performance|improv\w*|significan\w*|compar\w*|increase\w*|reduc\w*|outperform\w*|better|surpass\w*|"
    r"state[ -]of[ -]the[ -]art|sota|achiev\w*)\b|提升|提高|显著|超过|优于|改进|性能", re.I,
)
_VALUE = re.compile(r"\d\s*%|\b\d+[.]\d+\b")
_CONTROL = re.compile(r"\bbaselines?\b|基线", re.I)
_CONTEXT = re.compile(r"\b(?:related work|other (?:studies|papers)|references|bibliography|cited)\b|参考文献|相关工作|其他研究", re.I)


@dataclass(frozen=True)
class MethodHints:
    owned: bool
    data: int
    metrics: int
    comparison: int
    baseline: int

    @classmethod
    def read(cls, text: str) -> MethodHints:
        own = bool(_REPORT.search(text))
        data = 0
        if _CORPUS.search(text):
            split = min(2, len({w.casefold()[:3] for w in _SPLIT.findall(text)}))
            size = bool(_COUNT.search(text) and _ITEMS.search(text))
            data = split + 2 * size + bool(dataset_names(text))
        metrics = min(3, len({w.casefold() for w in _METRIC.findall(text)}))
        value = bool(_VALUE.search(text))
        compare, control = bool(_RESULT.search(text)), bool(_CONTROL.search(text))
        return cls(own, data, metrics, 1 + metrics + control if compare and value else 0,
                   1 + compare + value if control else 0)

    def strength(self, request: tuple[bool, ...]) -> int:
        return max((v for yes, v in zip(request, (self.data, self.metrics, self.comparison, self.baseline))
                    if yes), default=0)

    def weight(self, request: tuple[bool, ...]) -> float:
        return 1 + 0.25 * (self.owned + min(self.strength(request), 4))


_METHOD_TERMS = {
    "模型": "model", "指标": "metric", "架构": "architecture", "算法": "algorithm", "样本": "sample",
    "语料": "corpus", "数据集": "dataset", "基线": "baseline", "特征": "feature",
}


def method_keywords(part: QuestionPart) -> set[str]:
    """Small bilingual hints for local matches only. Keep them out of search prompts."""
    return {word for phrase, word in _METHOD_TERMS.items() if phrase in part.text}


def method_requests(query: str) -> list[tuple[bool, ...]]:
    """A methods prior must not compete with exact experimental settings or named comparisons."""
    parts = question_parts(query)
    if (not parts or any(_CONTEXT.search(p.text) or requested_fields(p) or (DIMENSIONS | {"resolution"}) & p.keywords
                         for p in parts)
            or len({p.names for p in parts if p.names}) > 1):
        return []
    return [tuple(bool(rx.search(p.text)) for rx in (_CORPUS, _MEASURE, _RESULT, _CONTROL)) for p in parts]


def prioritize_methods(
    requests: list[tuple[bool, ...]], bodies: list[str], pools: list[list[tuple[float, int]]], order: list[int],
) -> list[int]:
    """Keep the lead and original tail. Reconsider up to three places among existing lexical matches."""
    if len(pools) < 2 or len(pools) != len(requests) or not all(pools):
        return order
    cache: dict[int, MethodHints] = {}
    rankings: list[dict[int, float]] = []
    for request, pool in zip(requests, pools):
        weighted = {}
        for negative, rank in pool:
            if rank not in cache:
                cache[rank] = MethodHints.read(bodies[rank][:1600])
            weighted[rank] = -negative * cache[rank].weight(request)
        peak = max(weighted.values())
        if peak <= 0:
            return order
        rankings.append({rank: score / peak for rank, score in weighted.items()})

    front = list(dict.fromkeys([order[0], *(max(r, key=r.get) for r in rankings)]))
    # Normalize within each subquestion so a long question does not win
    # just by having more words. Give the remaining seats to strong matches
    # for the least represented aspects. A shared lead is not double-counted.
    while len(front) < 4:
        options = []
        for scores in rankings:
            remaining = [i for i in scores if i not in front]
            if not remaining:
                continue
            best = max(remaining, key=scores.get)
            owned = sum(scores.get(i, 0) > max(r.get(i, 0) for r in rankings if r is not scores) for i in front)
            options.append((scores[best] / (1 + owned), best))
        if not options:
            break
        front.append(max(options, key=lambda pair: pair[0])[1])
    return list(dict.fromkeys([*front[:4], *order]))
