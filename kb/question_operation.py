"""Identify a requested operation in a single original sentence, independently of BM25 rank."""
from __future__ import annotations

import re

from kb.chinese_answer_slots import _SKIP
from kb.evidence_excerpt_cues import Cue, _GRID, bibliography_fragment
from kb.evidence_questions import QuestionPart, local_concepts, mentions_name, settings
from kb.excerpt_boundaries import BLOCK_BOUNDARY, MAX_PREVIEW, SENTENCE_SPLIT

_AUTHOR = re.compile(
    r"\bwe\s+(?:(?:randomly|first|then|further|directly|also|only)\s+){0,2}"
    r"(?:use|choose|select|sample|adopt|employ|apply|introduce|implement|crop|extract|compute|construct|"
    r"combine|concatenate|fuse|encode|generate|transform|divide|split|train|resize|set)\b", re.I,
)
_UNCERTAIN = re.compile(
    r"\b(?:if|unless|except|might|could|may|previous(?:ly)?|prior|baseline|instead|unlike|whereas|"
    r"compared|comparison|against|ablation|alternative|other methods?|suppose|would|should|not|none)\b", re.I,
)
_BATCH = re.compile(r"\bbatch size\b[^.;,\d]{0,18}\d+\b", re.I)
_CROP = re.compile(r"\bcrop(?:s|ped|ping)?\b", re.I)
_COMPONENT = (
    ("空间", "spatial"), ("时间", "temporal"), ("通道", "channel"), ("光谱", "spectral"),
    ("局部", "local"), ("全局", "global"), ("频率", "frequency"),
)


def source_statement(quote: str, text: str) -> bool:
    """A cue must point to one actual sentence, not a fragment within a different claim."""
    return (30 <= len(quote) <= MAX_PREVIEW and quote.endswith(".")
            and not (_SKIP.search(quote) or _UNCERTAIN.search(quote) or bibliography_fragment(quote)
                     or BLOCK_BOUNDARY.search(quote))
            and bool(_AUTHOR.search(quote))
            and quote in {s.strip() for s in SENTENCE_SPLIT.split(text)})


def _crop_batch(part: QuestionPart, sentence: str) -> bool:
    return bool(re.search(r"裁[剪切取]|截取|图块|块大小", part.text) and "批" in part.text
                and _CROP.search(sentence) and _GRID.search(sentence) and _BATCH.search(sentence))


def component_anchor(part: QuestionPart, sentence: str, quotes: list[str]) -> int | None:
    """An explicit statement of membership must be retained alongside the component."""
    if "分支" not in part.text or len(part.names) != 1:
        return None
    for label, word in _COMPONENT:
        branch = rf"\b{word} branch\b"
        if label not in part.text or not re.search(branch, sentence, re.I):
            continue
        for i, quote in enumerate(quotes):
            if (_UNCERTAIN.search(quote) or _SKIP.search(quote) or not mentions_name(part, quote)):
                continue
            model = re.escape(part.names[0])
            if re.search(rf"\bour (?:proposed )?{model}(?![\w-])[^.;]{{0,100}}"
                         rf"\b(?:includ\w+|consist\w* of|contain\w*|compris\w*)\b[^.;]{{0,75}}{branch}", quote, re.I):
                return i
    return None


def experiment_context(part: QuestionPart, sentence: str, text: str, title: str) -> bool:
    """Only use title context for an unambiguous first-person training configuration."""
    return (len(part.names) == 1
            and bool(re.match(r"^\s*" + re.escape(part.names[0]) + r"\s*[:：]", title, re.I))
            and implementation_setting(part, sentence, text))


def implementation_setting(part: QuestionPart, sentence: str, text: str) -> bool:
    if not _crop_batch(part, sentence) or sentence not in text:
        return False
    before = text.partition(sentence)[0][-600:]
    section = re.split(r"\b(?:Implementation Details|Training Setup|Training Details)\b", before, flags=re.I)
    return (len(section) > 1 and bool(re.search(r"\b(?:optim\w*|learning rate|train\w*)\b", section[-1], re.I))
            and not _UNCERTAIN.search(section[-1])
            and not re.search(r"\b(?:for|train|training|using|with)\s+[A-Z][\w-]*(?:Net|Former|CNN)\b",
                              section[-1] + sentence))


def answers_operation(part: QuestionPart, cue: Cue, sentence: str) -> bool:
    """Test for the requested relationship, not a generic mention of the topic."""
    if len(cue.terms) < 2:
        return False
    if _crop_batch(part, sentence):
        return part.conditions <= (settings(sentence) | {"training"})
    if not part.conditions <= settings(sentence):
        return False
    text = part.text
    if part.quantity or re.search(r"为何|为什么|原因|优于|相比|比较|提高|提升|多少", text):
        return False
    if re.search(r"采样|抽取|取样|选取|划分", text):
        return (bool(re.search(r"\b(?:random\w*|uniform\w*|first|last|every|per|each|split\w*)\b", sentence, re.I))
                and bool(re.search(r"\b(?:classes|samples?|images?|frames?|sequences?|videos?|datasets?)\b", sentence, re.I))
                and (not re.search("类别|几类", text) or bool(re.search(r"\bclasses\b", sentence, re.I))))
    if len([group for group in local_concepts(part) if cue.terms & group]) < 2:
        return False
    if re.search("引导|指引|指导", text):
        return bool(re.search(r"\b(?:guided by|guidance of|using information from)\b", sentence, re.I))
    if re.search(r"用什么|采用|哪种|如何|怎样|哪些", text):
        # A stated purpose or a source-to-output relation distinguishes an
        # implementation detail from merely naming the proposed architecture.
        return bool(re.search(
            r"\bto (?:reduce|remove|avoid|improve|preserve|enable|obtain|capture|recover|extract|estimate)\b"
            r"|\b(?:extract|compute|obtain|derive|generate)\w*\b[^.;]{1,70}\bfrom\b"
            r"|\b(?:use|adopt|employ)\b[^.;]{1,70}\bas\b[^.;]{1,60}\bto\b", sentence, re.I,
        ))
    return False
