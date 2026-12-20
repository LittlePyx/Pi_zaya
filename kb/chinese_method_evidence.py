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
    r"\bwe (?:\w+ly )?(?:propos\w*|design\w*|develop\w*|introduc\w*|formulate\w*|construct\w*|"
    r"devise\w*|incorporate\w*|build|built|combin\w*|leverage\w*|choose|chose|pre[ -]?train(?:ed)?|fine[ -]?tun(?:e|ed)|adopt\w*|employ\w*|use[ds]?)\b"
    r"|\bour (?:\w+[ -]){0,3}(?:method|framework|network|module|model|approach) "
    r"(?:consists?|comprises?|uses?|integrates?|combines?|employs?|introduces?)\b", re.I,
)
_EXCLUDE = re.compile(
    r"\b(?:might|could|would|should|future|without|never|not|rather than using|plan to|intend to|"
    r"prior work|previous work|related work|hypothes\w*|ablation|baseline|supplementary)\b"
    r"|^(?:fig(?:ure)?|table|tab)\.?\s+\d", re.I,
)
_PURPOSE = re.compile(r"\b(?:to [a-z]{3,}|for [a-z]+ing|which|where|in order|because|instead of|by [a-z]+ing)\b", re.I)
# These variants apply only to local method matches. Preserve compound identifiers
# in the original text and never change the source used to bind a citation.
_VARIANTS = {
    "discrimination": "discriminator", "dehazed": "dehazing", "adaptor": "adapter",
    "extraction": "extract", "refinement": "refine", "enhancement": "enhance", "generation": "generate",
    "generated": "generate", "interaction": "interact", "optimization": "optimize",
}
_GENERIC = frozenset("type different example new general main approach model framework architecture method network "
                     "module image feature component information structure extract generate process".split())


@dataclass(frozen=True)
class MethodTarget:
    part: QuestionPart
    names: tuple[re.Pattern, ...]
    groups: tuple[frozenset[str], ...]
    conditions: frozenset[str]

    def score(self, sentence: str) -> float:
        """Require the action, named subjects and independent topics in one sentence."""
        if (not 30 <= len(sentence) <= MAX_PREVIEW or not sentence.endswith(".") or not _DECLARE.search(sentence)
                or _EXCLUDE.search(sentence) or BLOCK_BOUNDARY.search(sentence) or SENTENCE_SPLIT.search(sentence)
                or self.conditions - settings(sentence)
                or any(not pattern.search(sentence) for pattern in self.names)):
            return 0.0
        normalized = re.sub(r"\bde[ -]noising\b", "denoising", sentence, flags=re.I)
        terms = {_VARIANTS.get(t, t) for t in concepts(_words(normalized))}
        matched = [group for group in self.groups if terms & group]
        if not matched or (not self.names and (len(matched) < 2 or not any(g - _GENERIC for g in matched))):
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
        groups = local_concepts(replace(part, text=text)) if prefix else local_concepts(part)
        if not groups or (not subjects and len(groups) < 2):
            continue
        names = tuple(re.compile(r"(?<![\w-])" + re.escape(n) + r"(?![\w-])", re.I) for n in subjects)
        # Initialization and trainability denote operations or properties,
        # not an experiment's initial condition or training phase.
        conditions = settings(re.sub(r"初始化|可训练(?=参数|权重|变量)", " ", text))
        targets.append(MethodTarget(part, names, groups, conditions))
    return tuple(targets)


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
            if not _DECLARE.search(sentence) or bibliography_fragment(sentence):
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
    replace = min(available, key=lambda i: max(strengths[i], default=0))
    promoted = best[-1]
    result = order.copy()
    result[order.index(replace)], result[order.index(promoted)] = promoted, replace
    return result
