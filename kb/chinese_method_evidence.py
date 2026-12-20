"""Sentence-local method evidence for Chinese reading questions in an English paper."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from kb.evidence_questions import QuestionPart, _words, concepts, local_concepts, question_parts, settings
from kb.excerpt_boundaries import BLOCK_BOUNDARY, MAX_PREVIEW, SENTENCE_SPLIT
from kb.render_computation_cache import memoize_render_computation

_ASK = re.compile(r"如何|怎样|为何|为什么|什么|哪|目的|原理|机制|作用|解决|区别|设计|组成|思路|原因")
_SETTING = re.compile(
    r"多少|数据集|学习率|训练集|测试集|参数量|批量|批次|迭代|优化器|消融|评估|评价|指标|结果|局限|"
    r"算力|硬件|显存|运行时间|开销|得分|提升了|超出|实验设置|表格|引用编号|参考文献|是否|有没有|"
    r"\b(?:psnr|ssim|lpips|gpu|fps)\b", re.I,
)
_DECLARE = re.compile(
    r"\bwe (?:(?:\w+ly|further|then|first) )?(?:propos\w*|design\w*|develop\w*|introduc\w*|formulate\w*|construct\w*|"
    r"updat(?:e|ed)|parameteri[sz](?:e|ed)|decompos(?:e|ed)|replac(?:e|ed)|refin(?:e|ed)|"
    r"devise\w*|incorporate\w*|build|built|combin\w*|leverage\w*|choose|chose|pre[ -]?train(?:ed)?|fine[ -]?tun(?:e|ed)|adopt\w*|employ\w*|use[ds]?)\b"
    r"|\bour (?:\w+[ -]){0,3}(?:method|framework|network|module|model|approach) "
    r"(?:consists?|comprises?|uses?|integrates?|combines?|employs?|introduces?)\b", re.I,
)
_EXCLUDE = re.compile(
    r"\b(?:might|could|would|should|future|without|never|not|rather than using|plan to|intend to|"
    r"prior work|previous work|related work|corresponding authors?|hypothes\w*|ablation|baseline|supplementary)\b"
    r"|^(?:fig(?:ure)?|table|tab)\.?\s+\d", re.I,
)
_CHANGE = re.compile(r"\s+(?:changes|varies|evolves|adapts|increases|decreases)\s+(?:during|as|with|over|at)\b", re.I)
_FREQUENCY = re.compile(r"\b(high|low)[ -]frequenc(?:y|ies)\b", re.I)
_PURPOSE = re.compile(r"\b(?:to [a-z]{3,}|for [a-z]+ing|which|where|in order|because|instead of|by [a-z]+ing)\b", re.I)
# These variants apply only to local method matches. Preserve compound identifiers
# in the original text and never change the source used to bind a citation.
_VARIANTS = {
    "discrimination": "discriminator", "dehazed": "dehazing", "adaptor": "adapter",
    "extraction": "extract", "refinement": "refine", "enhancement": "enhance", "generation": "generate",
    "upsampling": "upsample", "downsampling": "downsample", "warping": "warp", "warped": "warp",
    "parameterized": "parameterize", "parameterization": "parameterize", "parameterise": "parameterize",
    "align": "alignment", "aligned": "alignment", "optimizing": "optimize", "optimized": "optimize",
    "generated": "generate", "interaction": "interact", "optimization": "optimize",
}
_GENERIC = frozenset("type different example new general main approach model framework architecture method network "
                     "module image feature component information structure extract generate process".split())


# Local to the method statement. Sampling a dataset and resampling a
# signal must not vote for each other. Correlated terms count only once.
_PROCEDURES = (
    (r"上采样", "upsample"), (r"下采样", "downsample"), (r"变形|扭曲", "warp"),
    (r"算子", "operator"), (r"字典", "dictionary"), (r"参数化", "parameterize"),
    (r"过拟合", "overfitting"), (r"逆核|逆滤波", "inverse"), (r"优化(?!器|后)", "optimize"),
    (r"分布", "distribution"), (r"亮度", "brightness"), (r"振动", "vibration"),
    (r"高频", "highfrequency"), (r"低频", "lowfrequency"), (r"轻量", "lightweight"), (r"稀疏", "sparse"),
    (r"多平面", "multiplane"), (r"匹配流|光流", "flow"), (r"一致性", "consistency"),
)


def _method_groups(part: QuestionPart) -> tuple[frozenset[str], ...]:
    text = part.text
    groups = list(local_concepts(part))
    if re.search(r"[上下]采样", text):
        groups = [g for g in groups if "sample" not in g]
    if "高光谱" in text:
        groups = [g for g in groups if "spectral" not in g]
        groups.append(frozenset({"hyperspectral", "hsi", "hsis"}))
    if "参数化" in text:
        groups = [g for g in groups if "parameter" not in g]
    if re.search(r"去相关|(?:移除|去除|消除).{0,8}相关性", text):
        groups = [g for g in groups if "correlation" not in g]
        groups.append(frozenset({"decorrelation", "decorrelate"}))
    for pattern, term in _PROCEDURES:
        if re.search(pattern, text) and not any(term in g for g in groups):
            groups.append(frozenset({term}))
    return tuple(groups)


@dataclass(frozen=True)
class MethodTarget:
    part: QuestionPart
    names: tuple[re.Pattern, ...]
    groups: tuple[frozenset[str], ...]
    conditions: frozenset[str]

    def score(self, sentence: str) -> float:
        """Require the action, named subjects and independent topics in one sentence."""
        if (not 30 <= len(sentence) <= MAX_PREVIEW or not sentence.endswith(".")
                or _EXCLUDE.search(sentence) or BLOCK_BOUNDARY.search(sentence) or SENTENCE_SPLIT.search(sentence)
                or self.conditions - settings(sentence)
                or any(not pattern.search(sentence) for pattern in self.names)):
            return 0.0
        declared = bool(_DECLARE.search(sentence))
        if not declared:
            # A named process can describe its own change in the active voice.
            # A mention of that name in another clause is insufficient.
            if len(self.names) != 1 or not re.search(r"变化|改变|调整", self.part.text):
                return 0.0
            if not any(_CHANGE.match(sentence, m.end()) for m in self.names[0].finditer(sentence)):
                return 0.0
        normalized = re.sub(r"\bde[ -]noising\b", "denoising", sentence, flags=re.I)
        terms = {_VARIANTS.get(t, t) for t in concepts(_words(normalized))}
        terms.update(m[1].lower() + "frequency" for m in _FREQUENCY.finditer(sentence))
        matched = [group for group in self.groups if terms & group]
        if not matched or ((not self.names or not declared) and (len(matched) < 2 or not any(g - _GENERIC for g in matched))):
            return 0.0
        return 3.0 + len(matched) + len(self.names) + 0.75 * bool(_PURPOSE.search(sentence))


@memoize_render_computation
def method_targets(query: str) -> tuple[MethodTarget, ...]:
    if "？" not in query or len(query) > 1600 or re.search(r"""["“”「」『』]""", query):
        return ()
    targets = []
    parts = question_parts(query)
    # A leading condition and the action after a comma can form one question.
    # Do not lend a name or phase across independent requests. Keep the action
    # part unchanged so preview and display still agree on its column.
    contexts = {}
    by_text = {p.text: p for p in parts}
    for question in re.split(r"[?？；;。！!\n]", query):
        prefix, comma, action = question.partition("，")
        if (comma and prefix.strip() in by_text and action.strip() in by_text
                and not _ASK.search(prefix) and not _SETTING.search(prefix)
                and query.count(action.strip()) == 1):
            contexts[action.strip()] = by_text[prefix.strip()]
    for part in parts:
        if _SETTING.search(part.text) or not _ASK.search(part.text):
            continue
        prefix = contexts.get(part.text)
        text = prefix.text + "，" + part.text if prefix else part.text
        subjects = tuple(dict.fromkeys((*prefix.names, *part.names))) if prefix else part.names
        groups = _method_groups(replace(part, text=text) if prefix else part)
        if not groups or (not subjects and len(groups) < 2):
            continue
        names = tuple(re.compile(r"(?<![\w-])" + re.escape(n) + r"(?![\w-])", re.I) for n in subjects)
        # Initialization and trainability denote operations or properties,
        # not an experiment's initial condition or training phase.
        conditions = settings(re.sub(r"初始化|可训练(?=参数|权重|变量)|实际(?=生成|输出)", " ", text))
        targets.append(MethodTarget(part, names, groups, conditions))
    return tuple(targets)


def _measurement_claims(parts: list[QuestionPart], text: str) -> bool:
    """Do not evict a direct named measurement just because its regional score is zero."""
    requests = [part for part in parts if part.numeric and len(part.names) >= 2]
    if not requests:
        return False
    for raw in SENTENCE_SPLIT.split(text):
        if len(raw) > MAX_PREVIEW or not re.search(r"(?:=|:|\bis\b|\bof\b)\s*[+-]?\d", raw):
            continue
        for part in requests:
            if all(re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", raw, re.I) for name in part.names):
                return True
    return False


def prioritize_method_claim(
    query: str, hits: list[dict], order: list[int], top_k: int, strengths: list[list[float]],
) -> list[int]:
    """Reserve one slot for a literal method statement inside a single ranked paper."""
    from kb.evidence_excerpt_cues import bibliography_fragment, fixed_selection, ranking_body
    from kb.excerpt_boundaries import single_page

    targets = method_targets(query)
    if not targets or top_k < 4 or len(order) <= top_k:
        return order
    primary = order[:top_k]
    if any(fixed_selection(hits[i]) for i in primary):
        return order
    parts = question_parts(query)
    leaders = {max(primary, key=lambda i: strengths[i][j]) for j in range(len(parts))}
    available = [i for i in reversed(primary[1:]) if i not in leaders and "_page_span" not in hits[i]]
    if not available:
        return order
    options = []
    head = order[:48]
    for i in head:
        hit = hits[i]
        if (not single_page(hit.get("meta") or {}) or fixed_selection(hit)
                or hit.get("_page_span") or float(hit.get("score") or 0) <= 0):
            continue
        body = ranking_body(hit, query)
        for raw in SENTENCE_SPLIT.split(body):
            sentence = raw.strip()
            if not (_DECLARE.search(sentence) or _CHANGE.search(sentence)) or bibliography_fragment(sentence):
                continue
            for j, target in enumerate(targets):
                if value := target.score(sentence):
                    options.append((value, j, i))
    if not options:
        return order
    peaks = [max((s for s, col, i in options if col == j and i in primary), default=0)
             for j in range(len(targets))]
    best = max(((s - peaks[j], s, -order.index(i), i) for s, j, i in options if i not in primary), default=None)
    if not best or best[0] <= 0:
        return order
    # A low initial rank is not a reason to evict a strong answer to a
    # different question. Keep the lead and the highest regional score for each.
    # A result can have no regional vote when its page also contains a table.
    available = [i for i in available if not _measurement_claims(parts, ranking_body(hits[i], query))]
    if not available:
        return order
    replace = min(available, key=lambda i: max(strengths[i], default=0))
    promoted = best[-1]
    result = order.copy()
    result[order.index(replace)], result[order.index(promoted)] = promoted, replace
    return result
