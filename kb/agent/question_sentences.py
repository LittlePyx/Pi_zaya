"""Rank literal, page-bound sentences for each independent question."""
from __future__ import annotations

import re
from dataclasses import dataclass

from kb.evidence_excerpt_cues import Cue, bibliography_fragment, excerpt_cues, ranking_body
from kb.evidence_page_spans import PageSpan
from kb.evidence_questions import QuestionPart, settings
from kb.excerpt_boundaries import MAX_PREVIEW

from .excerpt_context import after_heading, detached_cells, prose_ranges, title_or_ticks
from .question_pool import INITIAL_DEPTH, MAX_DEPTH, QuestionPool
from .question_relations import _SUBSTITUTION, method_relation, qualified_result, result_matches

_RESULT = re.compile(
    r"排名第二|第二名是|第二好|提高|领先|最佳|最好|更好|精度|性能|提升|表现|下降|优于|相差|对比|得分|增益|超过|变化|降低|逊|怎么变|变差|恶化|劣化|高还是低|更高还是更低|大还是小|更大还是更小",
)
_SETUP = re.compile(
    r"学习率|训练集|验证集|测试集|优化器|轮数|批量|训练设置|超参数|迭代|初始化|多少|尺寸|大小|样本数|划分|裁剪",
)
_RELATION = re.compile(
    r"\b(?:achiev\w*|outperform\w*|surpass\w*|exceed\w*|yield\w*|compar\w*|better|best|highest|lowest|"
    r"higher|lower|larger|smaller|degrad\w*|worsen\w*|increase\w*|decrease\w*|improv\w*|gain\w*|reduc\w*|boost\w*|drop\w*|enhanc\w*)\b", re.I,
)
_SETTING = re.compile(
    r"\b(?:using|training|train(?:ed)?|use[ds]?|adopt\w*|set|select\w*|contain\w*|collect\w*|consist\w*|"
    r"compris\w*|includ\w*|split|divid\w*|crop\w*|resiz\w*|sample[ds]?|employ\w*|initial\w*)\b", re.I,
)
_ACTION = re.compile(
    r"\b(?:consist\w*|employ\w*|utiliz\w*|use[ds]?|appl(?:y|ies|ied|ying)|"
    r"adopt\w*|combin\w*|integrat\w*|introduc\w*|propos\w*|design\w*|comput\w*|extract\w*|perform\w*|"
    r"updat\w*|generat\w*|construct\w*|transform\w*|convert\w*|exploit\w*|leverag\w*|estimat\w*|"
    r"concatenat\w*|fus(?:e[ds]?|ing)|defin\w*|fed|feed\w*|process\w*|encod(?:e[ds]?|ing)|"
    r"cluster\w*|group(?:s|ed|ing)?|connect\w*|accept\w*|devise\w*|resampl\w*|select\w*|align\w*|map(?:s|ped)?|build\w*|decompos\w*|modulat\w*|regard\w*|refin\w*)\b", re.I,
)
_HEDGE = re.compile(
    r"\b(?:not|never|cannot|could|may|might|would|unless|except|without|if|et al|future work|"
    r"previous(?:ly)?|prior (?:works?|methods?|studies)|other (?:works?|methods?)|existing (?:works?|methods?))\b",
    re.I,
)
_QUALIFIED_QUERY = re.compile(r"没有改善|未改善|没有提升|未提升|例外|计算成本|计算开销|运行时间|推理时间|集成")
_OWNER = re.compile(r"\b(?:we|our)\b", re.I)
_SKIP = re.compile(r"^\s*[•●]|^\s*(?:figure|fig\.?|table|algorithm|eq\.?)\s*[\dIVX]|\||!\[|\n\s*\n|<!--", re.I)

_DISTINCT = frozenset("image network model training train dataset test method experiment result feature data".split())


@dataclass(frozen=True)
class Answer:
    key: tuple[str, str]
    span: PageSpan
    score: float
    rank: int


# Match relations as well as topic words. These checks are local to a single
# sentence: a label elsewhere in a high-scoring chunk supplies no evidence.
_ROLES = tuple((re.compile(zh), re.compile(en, re.I)) for zh, en in (
    ("裁剪|裁切", r"\bcrop\w*"),
    ("稀疏", r"\bspars\w*"),
    ("注意力", r"\battention\b|\b(?:Q|query)\b.+\b(?:K|key)\b"),
    ("由哪|包含哪些|组成", r"\b(?:consist\w*|includ\w*|compris\w*|contain\w*|composed)\b"),
    ("灵感", r"\b(?:inspir\w*|motivat\w*)"),
    ("计算(?!开销|成本|资源|复杂度|负担|效率|量)", r"\b(?:comput\w*|calculat\w*|defin\w*)"),
    ("如何保证|如何确保", r"\b(?:same|identical|ensur\w*|consisten\w*)"),
    ("像素级", r"\bpixel"),
    ("更新", r"\bupdat\w*"),
    ("相互|彼此", r"\b(?:each other|mutual\w*|reciprocal\w*)\b"),
    ("查询", r"\b(?:quer(?:y|ies|ied)|Q)\b"),
    ("(?<!结构)相似", r"\bsimilar\w*"),
    ("分支", r"\bbranch\w*"),
    ("光学|拍摄设备", r"\b(?:camera|lens|optic|sensor|mirror|splitter)\w*"),
    ("同步拍摄", r"\b(?:synchron\w*|simultaneous\w*)"),
    ("消融", r"\b(?:ablat\w*|remov\w*|divid\w*|replac\w*|variant\w*|configuration\w*)\b"),
    ("损失函数", r"\bloss\w*"),
    ("优化器", r"\b(?:optimi[sz]er|adam\w*|sgd)\b"),
    ("预处理", r"\bpre[ -]?process\w*"),
    ("后处理", r"\bpost[ -]?process\w*"),
    ("分贝", r"(?<![A-Za-z])dB\b"),
    ("训练集", r"\btrain(?:ing)?\b"),
    ("验证集", r"\bvalidation\b"),
    ("测试集", r"\btest(?:ing)?\b"),
))


def publication_header(quote: str) -> bool:
    """A venue/date line is not a measured value for a quantitative question."""
    return bool(re.search(
        r"\b[A-Z]{2,8}\s*[’']\d\d,\s*(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
        r"[a-z]*\s+\d{1,2}.{0,32}?\b20\d\d\b", quote[:140],
    ))


def _supports(part: QuestionPart, sentence: str, cue: Cue, preceding: str = "") -> float:
    """No rank bonus can turn an unsupported subject or a different condition into an answer."""
    relation = method_relation(part.text, sentence)
    if relation < 0:
        return 0
    sparse = cue.score < 2 or len(cue.terms) < 2 or not cue.terms - _DISTINCT
    if sparse and relation < 2 and not _QUALIFIED_QUERY.search(part.text):
        return 0
    if _HEDGE.search(sentence):
        if (_HEDGE.findall(sentence.lower()) not in (["except"], ["without"])
                or not qualified_result(part.text, sentence)):
            return 0
        relation = max(relation, 4)
    anchored = relation >= 2 and _OWNER.search(sentence) and (
        relation >= 4 or (part.names and cue.terms - _DISTINCT)
    )
    if not anchored and sparse:
        return 0
    missing = part.conditions - settings(sentence)
    if re.search("峰值信噪比|理论依据|模型或理论", part.text) and not re.search("标称|额定|最高|理论值", part.text):
        missing -= {"rated"}
    if "初始化" in part.text and re.search(r"\binitiali[sz]", sentence, re.I):
        missing -= {"initial"}
    if "actual" in missing and "运行效率" in part.text and relation >= 2:
        missing &= settings(part.text.replace("运行效率", "效率"))
    if "actual" in missing and "运行时间" in part.text and relation >= 4:
        missing &= settings(part.text.replace("运行时间", "耗时"))
    if missing or _SKIP.search(sentence) or publication_header(sentence):
        return 0
    roles = [en for zh, en in _ROLES if zh.search(part.text)]
    if any(not en.search(sentence) for en in roles):
        return 0
    owned = bool(_OWNER.search(sentence))
    for n in part.names:
        name = r"(?<![\w-])" + re.escape(n).replace(r"\-", r"-\s?") + r"(?!\w|-(?!branch\b))"
        if re.search(name, sentence, re.I):
            continue
        # A setup may continue the preceding sentence naming the model.
        if not (len(part.names) == 1 and owned and cue.value and len(cue.terms) >= 3
                and re.search(name, preceding, re.I) and _SETTING.search(preceding)
                and not _HEDGE.search(preceding) and not _RELATION.search(preceding)
                and not re.search(r"\b(?:instead|in place of|rather than|replace\w*|versus|whereas|but)\b",
                                  preceding, re.I)):
            return 0
    if not part.names and not owned and len(cue.terms) < 3:
        return 0
    if _SUBSTITUTION.search(part.text):
        if not (owned or part.names):
            return 0
    elif (relation >= 2 and re.match("为了?", part.text) and "，" in part.text
          and re.search("如何|怎样|什么|哪", part.text.split("，", 1)[1])
          and not _RESULT.search(part.text.split("，", 1)[1]) and not part.quantity):
        # A purpose such as improving efficiency is not a request for
        # a measured gain when the question asks how two stages connect.
        if not (_ACTION.search(sentence) and (owned or part.names)):
            return 0
    elif (_RESULT.search(part.text) or relation == 3) and not re.search("取了多少|选取|抽取", part.text):
        if not result_matches(part.text, sentence):
            return 0
        if relation != 3 and (not _RELATION.search(sentence) or (part.quantity and not cue.number)):
            return 0
        if not (cue.value or owned or part.names or re.search(r"\b(?:best|highest|lowest)\b", sentence, re.I)):
            return 0
    elif _SETUP.search(part.text) or part.quantity:
        if not cue.value or not _SETTING.search(sentence):
            return 0
    elif not _ACTION.search(sentence) or not (owned or part.names):
        return 0
    if "分别" in part.text and not re.search(r"\b(?:and|respectively|whereas|while)\b", sentence, re.I):
        return 0
    return cue.score + 2 * cue.value + owned + cue.technical_phrase + len(roles) + relation


def _sentences(text: str, *, allow_qualified: bool = False):
    for a, b in prose_ranges(text):
        value = text[a:b].strip()
        if not value.endswith((".", "。")) or len(value) < 32:
            continue
        sentence = after_heading(value)
        if ("\n" in sentence or not 32 <= len(sentence) <= MAX_PREVIEW or _SKIP.search(sentence) or (not allow_qualified and _HEDGE.search(sentence))
                or bibliography_fragment(sentence) or title_or_ticks(sentence) or detached_cells(sentence)):
            continue
        end = a + len(text[a:b].rstrip())
        yield sentence, PageSpan(end - len(sentence), end)


def _preceding(text: str, span: PageSpan) -> str:
    before = text[max(0, span.start - MAX_PREVIEW):span.start].rstrip(" \t")
    if before.endswith("."):
        return re.split(r"\n|(?<=\.)\s+", before[:-1])[-1]
    return ""


def rank_sentences(
    query: str, parts: tuple[QuestionPart, ...], pool: QuestionPool, *, independent_only: bool = False,
) -> dict[str, list[Answer]]:
    """Expand only unanswered columns. A block can supply a distinct span to each column."""
    answers: dict[str, list[Answer]] = {p.text: [] for p in parts}
    for low, high in ((0, INITIAL_DEPTH), (INITIAL_DEPTH, MAX_DEPTH)):
        pending = [p for p in parts if not answers[p.text]]
        if not pending:
            break
        for key, block in pool.blocks.items():
            ranks = block.ranks
            if independent_only and "" in ranks:
                # Already examined both joint windows for this unanswered question.
                continue
            positions = {p.text: min(ranks.get("", high + 1), ranks.get(p.text, high + 1)) for p in pending}
            active = [p for p in pending if low < positions[p.text] <= high]
            if not active:
                continue
            text = ranking_body(block.hit, query)
            qualified = any(_QUALIFIED_QUERY.search(p.text) for p in active)
            for sentence, span in _sentences(text, allow_qualified=qualified):
                if not (_ACTION.search(sentence) or _RELATION.search(sentence) or _SETTING.search(sentence)
                        or "respectively" in sentence):
                    continue
                preceding = _preceding(text, span)
                for part, cue in zip(active, excerpt_cues(active, sentence)):
                    score = _supports(part, sentence, cue, preceding)
                    if score >= 4 and text.count(sentence) == 1 and block.hit["text"][span.start:span.end] == sentence:
                        answers[part.text].append(Answer(key, span, score, positions[part.text]))
    for values in answers.values():
        values.sort(key=lambda a: (-a.score, a.rank, a.key, a.span))
    return answers
