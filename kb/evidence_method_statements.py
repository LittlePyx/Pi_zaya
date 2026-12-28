"""Local, sentence-bound evidence for generic questions about the study itself."""
from __future__ import annotations

import re
from collections.abc import Iterator

from kb.evidence_questions import QuestionPart, _words, concepts
from kb.excerpt_boundaries import SENTENCE_SPLIT

_DIRECTION = re.compile(
    r"\b(forward|backward)\b[^,;:.]{0,40}?\b(?:acts?|serves?|(?:is|are) used)\s+as\s+\w+"
    r"|\b(?:use[ds]?|utilize[ds]?)\s+(?:the\s+)?(forward|backward)\b[^,;:.]{0,32}?\bas\s+\w+", re.I,
)


def asks_direction_roles(text: str) -> bool:
    return "前向" in text and "后向" in text and bool(re.search(r"充当|扮演|角色", text))


def states_direction_roles(sentence: str) -> bool:
    if re.search(r"\b(?:not|never|might|may|cannot|unless)\b", sentence, re.I):
        return False
    return {match.lower() for pair in _DIRECTION.findall(sentence) for match in pair if match} == {
        "forward", "backward",
    }


_MOTION = (
    r"(?:improv(?:e[ds]?|ing|ements?)|increas(?:e[ds]?|ing)|decreas(?:e[ds]?|ing)|"
    r"reduc(?:e[ds]?|ing|tions?)|gains?|drops?|better|higher|lower|faster|slower|outperform(?:s|ed)?)"
)
_MOTION_ZH = r"(?:提升|提高|改进|降低|减少|增加|下降|增长|上升|超过)"
_CHANGE_REQUEST = re.compile(rf"\b{_MOTION}\b|{_MOTION_ZH}", re.I)
_AMOUNT = r"(?<![a-z0-9.])\d+(?:\.\d+)?[ -]?(?:[%％]|(?:percentage[ -])?points?\b|个百分点)"
_REPORTED_CHANGE = re.compile(
    rf"(?:\b{_MOTION}\b(?: [\w-]+){{0,3}} (?:by|of)|\b{_MOTION}\b|{_MOTION_ZH}了?)\s*"
    rf"(?:(?:about|approximately|over|up to) |约)?{_AMOUNT}(?!\s+(?:of|to)\b)"
    rf"|{_AMOUNT}(?:[ -](?:relative |absolute )?{_MOTION}\b|\s*的?{_MOTION_ZH})", re.I,
)
_GENERAL = frozenset(
    "how by over well previous proposed new prior model method system approach author performance "
    "relative absolute point percentage amount large much compared compare achieve show reported".split()
)


def change_clauses(part: QuestionPart, sentence: str) -> Iterator[str]:
    """Skip unrelated proportions and keep a change in its own clause."""
    if not _CHANGE_REQUEST.search(part.text):
        return
    topic = set(concepts(_words(_CHANGE_REQUEST.sub(" ", part.text)))) - _GENERAL
    for clause in re.split(r"[;；。]|\b(?:but|while|whereas)\b", sentence, flags=re.I):
        if (_REPORTED_CHANGE.search(clause) and (not topic or topic.intersection(concepts(_words(clause))))
                and not re.search(r"\b(?:if|would|might|could|will|may|can)\b|可能|如果|有望|预计|计划", clause, re.I)):
            yield clause


_ASK = re.compile(
    r"\b(?:how (?:many|big|large|much data)|size|number|amount|count|volume)\b|多少|几(?:个|名|条|张|例)|规模|数量|多大|样本量", re.I,
)
_DATA = re.compile(
    r"\b(?:data(?:\s*sets?)?|corpus|corpora|samples?|cohorts?|participants?|patients?|subjects?|"
    r"examples?|instances?|(?:training|test|dev|validation) sets?)\b|数据|语料|样本|队列|受试者|参与者|"
    r"病例|患者|训练集|验证集|测试集", re.I,
)
_SETTING = re.compile(
    r"\b(?:(?:mini[ -]?)?batch|patch|kernel|filter|window|vocabulary|embedding|input|image|model|hidden|"
    r"layer|step|feature|token|buffer) sizes?\b|\b(?:how many|number of) (?:data ?sets|corpora|cohorts|"
    r"classes|groups|categories|features|labels|models|epochs|batches)\b|批(?:量|次)|步长|卷积核|分辨率|尺寸|维度|"
    r"(?:多少|几)个?(?:数据集|模型|类别|标签|特征)", re.I,
)
_QUANTITY = r"(?:[1-9]\d{0,8}(?:,\d{3}){0,3}(?:\.\d+)?(?:\s*(?:thousand|million|billion|[kKmM]))?)"
_COUNT = re.compile(
    rf"(?<![\w.,+−-]){_QUANTITY}\s+(?:(?:labeled|annotated|training|test|validation|distinct|unique|"
    r"additional|unlabeled|positive|negative|valid|individual|paired)\s+){0,2}"
    r"(?:examples|samples|pairs|participants|subjects|patients|observations|recordings|measurements|images|"
    r"videos|stories|records|documents|dialogues?|conversations|instances|articles|messages|tweets|words|"
    r"tokens|sentences|questions|reviews|scans|cases|respondents|interviews|scenes|frames|trials)\b"
    rf"|(?<![a-z0-9.,+−-]){_QUANTITY}\s*[万亿]?\s*(?:名(?:患者|受试者|参与者)|例|条(?:数据|记录|样本|语料)|"
    r"张(?:图片|图像)|个(?:样本|实例|数据点|病例|受试者|文档|句子|问题))"
    rf"|\b(?:data\s*set|corpus|cohort|(?:training|validation|test) set)\s+size\s*(?:is|was|=|:|of)?\s*"
    rf"{_QUANTITY}(?![\w%]|[.,]\d)", re.I,
)
_DATA_VOLUME = re.compile(
    rf"(?<![\w.,+−-]){_QUANTITY}\s+(?:(?:web)?pages|queries|texts|titles)\b", re.I,
)
_BATCH_PREFIX = re.compile(
    r"\b(?:mini[ -]?)?batch(?:es)?\b[^.!?;:\n]{0,28}$|(?:每批|批量|批次)[^。？！；\n]{0,12}$", re.I,
)
_PER_BATCH = re.compile(
    r"\s*(?:\b(?:per|in each|for each|each)\b|/|每|一批)", re.I,
)


def asks_sample_count(text: str) -> bool:
    return bool(_ASK.search(text) and _DATA.search(text) and not _SETTING.search(text))


def sample_count(text: str, *, corpus: bool = False) -> bool:
    """A lexical ranking cue only. Never infer or transfer a value to another passage."""
    for pattern in ((_COUNT, _DATA_VOLUME) if corpus else (_COUNT,)):
        for match in pattern.finditer(text):
            if (not _BATCH_PREFIX.search(text, max(0, match.start() - 48), match.start())
                    and not _PER_BATCH.match(text, match.end())):
                return True
    return False


# A specified dataset, phase, language, population or model needs its own
# subject check. These two shortcuts are only for unqualified questions.
_GENERIC = re.compile(
    r"\b(?:what|which|how|many|big|much|large|was|were|is|are|did|do|the|a|an|our|this|that|their|"
    r"they|authors?|paper|study|research|experiment|in|of|for|use[ds]?|employ(?:ed)?|adopt(?:ed)?|"
    r"select(?:ed)?|choose|chosen|used|model|size|number|count|dataset|data|set|corpus|samples?|"
    r"contains?|collect(?:ed)?|have|had)\b|"
    r"这(?:篇|个|项)|本文|文章|论文|研究|作者|使用|采用|选择|模型|数据集?|语料库?|样本量?|包含|"
    r"多少|多大|哪种|什么|哪个|哪些|规模|数量|一共|总共|收集|[的在了有是为共条名个]|[\s?？,，.。]+", re.I,
)
_COLLECT = re.compile(
    r"\b(?:we|our (?:team|group|study)) (?:collected|recruited|enrolled|gathered|obtained|used|included|"
    r"analyzed|analysed|annotated|recorded) (?:a total of |approximately |over )?$"
    r"|(?:我们|本文|本研究)(?:共|一共)?(?:招募|获得|收集|采集|纳入|使用|分析)(?:了|共)?$", re.I,
)
_NAMED_MODEL = re.compile(
    r"(?:\b(?i:we|our (?:team|group|study)) (?i:use[ds]?|adopt(?:ed)?|employ(?:ed)?|chose|selected) "
    r"(?:(?:the|a|an) )?|(?:我们|本文|本研究)(?:使用|采用|选择)了?\s*)"
    r"(?!(?:New|Same|Final|Baseline|Proposed|Best|Large|Small)\b)[A-Z][A-Za-z0-9-]{1,48}(?: model\b|\s*模型)",
)


def requested_role(part: QuestionPart) -> str:
    if part.names or part.context or part.conditions or _GENERIC.sub("", part.text):
        return ""
    if asks_sample_count(part.text):
        return "sample_count"
    if not _ASK.search(part.text) and re.search(r"\bmodel\b|模型", part.text, re.I):
        return "model"
    return ""


def declared_roles(text: str) -> set[str]:
    """Require the authors' action and its literal object and value in one sentence."""
    roles = set()
    for sentence in SENTENCE_SPLIT.split(text):
        sentence = sentence.strip()
        if _NAMED_MODEL.match(sentence):
            roles.add("model")
        match = _COUNT.search(sentence)
        if (match and _COLLECT.fullmatch(sentence, 0, match.start())
                and not _PER_BATCH.match(sentence, match.end())):
            roles.add("sample_count")
    return roles
