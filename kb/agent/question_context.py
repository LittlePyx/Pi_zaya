"""Whole source sentences with a local antecedent and an explicit answer relation."""
from __future__ import annotations

import re

from kb.evidence_excerpt_cues import _BROAD, _NUMERIC
from kb.evidence_questions import QuestionPart, _words, concepts, settings
from kb.excerpt_boundaries import SENTENCE_SPLIT, displayed_excerpt, safe_gap


_SEQUENCE = re.compile(
    r"\b(?:first|initially)\s+set (?:the )?(?:[\w-]+ ){0,5}(?:size|learning rate)\s+to\s+"
    r"\d+(?:\.\d+)?\s+(?:and )?(?:later|then|subsequently)\s+(?:(?:increase|decrease|change|adjust)[ds]? "
    r"(?:it )?)?to\s+\d+(?:\.\d+)?[.]$", re.I,
)
_NEXT = re.compile(
    r"^(?:following this|after (?:this|that)|next|subsequently|then), .{1,140}\b(?:is|are|was|were) "
    r"(?:applied|used|employed|adopted) to [a-z]", re.I,
)
_COMPARISON = re.compile(
    r"\b(?:improvement|increase|decrease|gain|advantage)\b.{0,70}\b(?:over|against|compared (?:to|with))\b", re.I,
)
_CRITERION = re.compile(r"\b(?:chosen|selected|ranked|judged|evaluated|determined) (?:based on|by|using)\b", re.I)
_DIRECTION = re.compile(r"(?:加入|增加|添加|使用|引入)\s*([A-Za-z][A-Za-z0-9-]*).*?(?:相比|相较于?)\s*([A-Za-z][A-Za-z0-9-]*)")
_TABLE = re.compile(r"(?:表|(?<![A-Za-z])table)\s*([ivx]+|\d+)(?![a-z0-9])", re.I)
_BATCH = re.compile(
    r"\b(?:each|every)\s+batch (?:comprises|contains|includes|consists of) \d+ "
    r"(?:randomly )?cropped (?:image )?patches of size \d+\s*[×x]\s*\d+\b", re.I,
)


def needs_context(query: str) -> bool:
    return bool(re.search(r"后来|随后|然后|后续|采用|如何|怎样|什么技术|标准|准则|依据|指标|相比|相较|每批", query))


def possible_context(sentence: str) -> bool:
    return any(rx.search(sentence) for rx in (_NEXT, _SEQUENCE, _CRITERION, _COMPARISON, _BATCH))


def _named(part: QuestionPart, sentence: str) -> bool:
    return all(re.search(r"(?<![\w-])" + re.escape(n) + r"(?![\w-])", sentence, re.I) for n in part.names)


def _same_table(part: QuestionPart, sentence: str) -> bool:
    requested = _TABLE.findall(part.text)
    printed = _TABLE.findall(sentence)
    return len(requested) == len(printed) == 1 and requested[0].casefold() == printed[0].casefold()


def _schedule(part: QuestionPart, sentence: str) -> bool:
    if not (part.quantity and part.names and "initial" in part.conditions
            and re.search(r"后来|随后|然后|后续", part.text)
            and part.conditions - {"initial"} <= settings(sentence) and _SEQUENCE.search(sentence)
            and _named(part, sentence)):
        return False
    if "大小" in part.text:
        if not re.search(re.escape(part.names[-1]) + r" size to\b", sentence, re.I):
            return False
    elif "学习率" not in part.text or "learning rate" not in sentence.lower():
        return False
    return True


def _criterion(part: QuestionPart, left: str, right: str) -> bool:
    if not (part.names and re.search(r"标准|准则|依据|指标", part.text)):
        return False
    anchor = SENTENCE_SPLIT.split(left)[-1]
    years = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", part.text)
    if years:
        if len(years) != 1 or len(part.names) != 1 or not re.search(
            r"(?<![\w-])" + re.escape(part.names[0]) + r"\s*" + years[0] + r"(?![\w-])", anchor, re.I,
        ):
            return False
    elif not _named(part, anchor):
        return False
    if re.search(r"获胜|胜者|冠军", part.text) and not re.search(r"\bwinners?\b", right, re.I):
        return False
    return bool(_CRITERION.search(right))


def _followup(part: QuestionPart, shown: str, extra: str) -> bool:
    if part.numeric or not _NEXT.search(extra) or not re.search(r"采用|如何|怎样|什么技术", part.text):
        return False
    if not re.search(r"\b(?:first|initially)\b", shown, re.I) or not _named(part, shown):
        return False
    left = part.keywords.intersection(concepts(_words(shown))) - _BROAD
    right = part.keywords.intersection(concepts(_words(extra))) - _BROAD
    return bool(left and right - left and part.conditions <= settings(shown + " " + extra))


def _contrast(part: QuestionPart, extra: str, shown: str) -> bool:
    if not (_same_table(part, extra) and len(part.names) >= 3 and _named(part, extra)
            and re.search(r"相比|相较", part.text) and re.match(r"(?:In|By) contrast,", shown, re.I)):
        return False
    direction = _DIRECTION.search(part.text)
    comparison = _COMPARISON.search(extra)
    return bool(direction and comparison and _NUMERIC.search(extra) and _NUMERIC.search(shown)
                and re.search(r"(?<![\w-])" + re.escape(direction[1]) + r"(?![\w-])", extra[:comparison.start()], re.I)
                and re.search(r"(?<![\w-])" + re.escape(direction[2]) + r"(?![\w-])", extra[comparison.end():], re.I))


def _batch(part: QuestionPart, parts: list[QuestionPart], shown: str, extra: str, gap: str) -> bool:
    # Keep the entire numeric table. A separate training claim must still
    # carry its own model, count, and dimensions, with no competing setting.
    if "低分辨率" in part.text and not re.search(r"\bfrom (?:the )?(?:LR|low[- ]resolution)\b", extra, re.I):
        return False
    if "生成" in part.text and not re.search(r"\b(?:generat|creat|form|construct)\w*\b", extra, re.I):
        return False
    return bool(part.names and "training" in part.conditions and _named(part, extra)
                and re.search(r"每批.*裁.*多少.*(?:多大|尺寸|大小)", part.text)
                and _BATCH.search(extra) and part.conditions <= settings(extra)
                and re.search(r"\btraining (?:setup|details):", shown, re.I)
                and any(_same_table(p, shown) for p in parts)
                and len(gap) < 320 and not re.search(
                    r"[;:\n]|\b(?:batch|crop\w*|patch\w*|train\w*|test\w*|validation|instead|except|other|different|"
                    r"ablation|alternative|data ?set|however|correction|baseline)\b", gap, re.I))


def extend(
    parts: list[QuestionPart], text: str, sentences: list[str], meta: dict,
) -> dict | None:
    """Keep existing context and bind one unambiguous continuation within the page."""
    raw = meta["local_evidence_excerpt"]
    if (meta.get("excerpt_left_clipped") or meta.get("excerpt_right_clipped")
            or meta.get("local_excerpt_sentence")):
        return None
    visible = displayed_excerpt(raw, meta) if meta.get("local_excerpt_joined") else raw
    if not visible:
        # A non-replayable elision falls back to a single rendered sentence.
        # Keep it only when that exact sentence ends the source interval.
        from .tools import _extract_readable_evidence_sentence

        visible = _extract_readable_evidence_sentence({"text": text, "meta": meta})
        anchor = SENTENCE_SPLIT.split(raw)[-1]
        if not visible or " ".join(anchor.split()).rstrip(".") != visible.rstrip("."):
            return None
        raw = visible = anchor
        meta = {k: v for k, v in meta.items() if k not in ("local_excerpt_gaps", "local_excerpt_joined")}
    if text.count(raw) != 1 or not safe_gap(visible):
        return None
    start = text.index(raw)
    end = start + len(raw)
    options = []
    for sentence in sentences:
        if sentence in raw or text.count(sentence) != 1 or not safe_gap(sentence):
            continue
        a = text.index(sentence)
        b = a + len(sentence)
        new = meta.copy()
        if a > end and not text[end:a].strip(" \t") and any(
            _followup(p, visible, sentence) or _criterion(p, visible, sentence) for p in parts
        ):
            value = text[start:b]
        elif b < start and not text[b:start].strip(" \t") and not meta.get("local_excerpt_gaps") and any(
            _schedule(p, sentence) or _contrast(p, sentence, visible) for p in parts
        ):
            value = text[a:end]
        elif a > end and not meta.get("local_excerpt_joined") and any(
            _batch(p, parts, visible, sentence, text[end:a]) for p in parts
        ):
            value = text[start:b]
            new["local_excerpt_gaps"] = [[len(raw), a - start]]
        else:
            continue
        new.update(local_evidence_excerpt=value, local_excerpt_joined=True)
        replay = displayed_excerpt(value, new)
        if visible in replay and sentence in replay:
            options.append(new)
    return options[0] if len(options) == 1 else None
