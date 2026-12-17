"""Small, local salience signals for methods in an already selected study."""
from __future__ import annotations

import re
from dataclasses import dataclass

from kb.evidence_fields import dataset_names, requested_fields
from kb.evidence_method_statements import asks_sample_count, change_clauses, sample_count
from kb.evidence_questions import DIMENSIONS, QuestionPart, question_parts, settings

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


_DATA_SOURCE = re.compile(
    r"\b(?:from|consists? of|compris\w*|contains?|includes?|(?:used|collected|obtained) (?:for|in)|"
    r"(?:train\w*|evaluat\w*|test\w*) on|based on)\b|来自|来源|收集|采集|包含|组成", re.I,
)
_DATA_NAME = re.compile(
    r"\b(?:[A-Z][a-z]+[A-Z]\w*|[A-Z]{2,})\b|"
    r"\b(?:drawn from|obtained from|evaluated on|trained on) (?:the )?[A-Z][\w-]+"
)
_TENTATIVE = re.compile(
    r"[?？…]|\[\.{3}\]|\b(?:future work|we (?:plan|intend|hope|aim) to|we will|we would|previous studies|"
    r"prior work|related work|hypothetically|if we)\b|未来工作|计划在|我们将|相关工作|如果我们", re.I,
)
_MEASURED = re.compile(r"\b(?:measur\w*|evaluat\w*|report\w*|calculat\w*|comput\w*|score\w*)\b|评估|衡量|计算|报告", re.I)
_PHASE = frozenset({"pretraining", "finetuning", "training", "inference", "validation", "test", "rated", "optimized"})


_ANNOTATION_WORK = re.compile(
    r"^\s*(?:(?:the|our|these|\d+)\s+)?crowd[ -]?sourced\s+(?:workers?|annotators?)\s+"
    r"(?:(?:was|were)\s+)?(?:assigned|annotated|labelled|labeled|rated|asked|recruited|judged)\b"
    r"|^\s*we\s+(?:asked|recruited|hired)\s+(?:\d+\s+)?crowd[ -]?sourced\s+(?:workers?|annotators?)\b"
    r"|^\s*we (?:use[ds]?|did not use|never used) (?:an? |the )?crowd[ -]?sourc"
    r"(?:ing\b|ed (?:workers?|annotators?)\b)"
    r"|^\s*(?:我们|本研究|本文)(?:未|没有)?(?:采用|使用)了?众包"
    r"|^\s*(?:我们|本研究|本文)?(?:招募|聘请|邀请)了?(?:\s*\d+\s*名)?众包(?:标注员|标注者)"
    r"|^\s*众包(?:标注者|标注员)(?:完成了|给出|评定|标注了)", re.I,
)
_CROWD = r"crowd[ -]?sourc(?:ing|ed)"
_CROWD_USE = re.compile(
    rf"^(?:did|do|does)\b[^?;]{{0,40}}\b(?:use|employ|adopt|recruit) (?:(?:an?|the) )?{_CROWD}"
    r"(?:\s+(?:platforms?|workers?|annotators?|services?))?(?=$|\s+(?:for|to|in|as|on)\b)"
    rf"|^(?:was|were|is|are) (?:the )?{_CROWD}(?: (?:platforms?|workers?|annotators?))? (?:used|employed|recruited)\b"
    r"|(?:是否|有没有)(?:使用|采用|通过|招募)了?众包(?:$|标注|人员|方式|平台|服务|工作者)", re.I,
)


def is_method_statement(sentence: str) -> bool:
    return not _TENTATIVE.search(sentence)


def asks_crowd_use(part: QuestionPart) -> bool:
    """Only the use of crowd workers. A platform name, fee or head count needs its own evidence."""
    return bool("crowdsource" in part.keywords and not (part.numeric or part.names or part.context or part.conditions)
                and _CROWD_USE.search(part.text))


def reports_crowd_work(sentence: str) -> bool:
    return bool(_ANNOTATION_WORK.match(sentence) and is_method_statement(sentence) and not re.search(
        r"\b(?:(?:previous|prior|earlier) (?:work|studies|study|papers?)|would|hypothetical)\b|以往|之前|此前",
        sentence, re.I,
    ))


def matches_method_subject(part: QuestionPart, sentence: str) -> bool:
    if any(not re.search(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])", sentence.casefold())
           for name in part.names or part.context):
        return False
    if part.conditions & _PHASE and not (part.conditions & _PHASE) <= settings(sentence):
        return False
    requested = {v.lower() for v in _METRIC.findall(part.text)}
    return not requested or requested <= {v.lower() for v in _METRIC.findall(sentence)}


def method_answers(
    parts: list[QuestionPart], requests: list[tuple[bool, ...]], sentence: str,
) -> list[float]:
    """Score one visible sentence for selection, never for acceptance as a verified answer."""
    scores = [0.0] * len(parts)
    if not requests or not is_method_statement(sentence):
        return scores
    hints = MethodHints.read(sentence)
    corpus = bool(_CORPUS.search(sentence))
    names = bool(corpus and (_DATA_NAME.search(sentence) or dataset_names(sentence)))
    sourced = bool(corpus and _DATA_SOURCE.search(sentence))
    amount = any(token in sentence for token in ("%", "％", "点")) or "point" in sentence.lower()
    for j, (part, (data, metric, comparison, baseline)) in enumerate(zip(parts, requests)):
        change = amount and not baseline and any(
            matches_method_subject(part, clause) for clause in change_clauses(part, sentence)
        )
        annotation = asks_crowd_use(part) and reports_crowd_work(sentence)
        if not (annotation or data or metric or comparison or baseline or change or "data" in part.keywords):
            continue
        if not matches_method_subject(part, sentence):
            continue
        metric = metric or {"performance", "measure"} <= part.keywords
        if metric and hints.metrics:
            scores[j] = 3.5 if hints.owned or _MEASURED.search(sentence) or _MEASURE.search(sentence) else 2.75
        if data or "data" in part.keywords:
            if asks_sample_count(part.text):
                if sample_count(sentence, corpus=corpus):
                    scores[j] = max(scores[j], 3.5)
            elif sourced and (names or hints.owned):
                scores[j] = max(scores[j], 2.5)
        if change:
            scores[j] = max(scores[j], 2.5)
        if annotation:
            scores[j] = max(scores[j], 4.0)
        if baseline and hints.baseline and hints.owned:
            scores[j] = max(scores[j], 2.5)
    return scores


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
