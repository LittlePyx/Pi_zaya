"""Recognize narrowly linked, adjacent evidence without changing the stored text."""
from __future__ import annotations

import re
from collections.abc import Iterator

from kb.evidence_fields import dataset_names
from kb.evidence_questions import QuestionPart, _RANGE, _words, concepts, settings
from kb.excerpt_boundaries import BLOCK_BOUNDARY, MAX_PREVIEW, SENTENCE_SPLIT

_AXIS_TICKS = re.compile(r"(?:^|\n)(?:[ \t]*[-+−]?\d{1,4}(?:\.\d+)?[ \t]*\n){4}")
_LEGEND = re.compile(r"(?m)^([A-Za-z][\w-]{2,40}),[ \t]+\d+(?:\.\d+)?[ \t]+[A-Za-z]+\b")
_TRAILING_NOTE = re.compile(
    r"[1-9]\d?[ \t]*\r?\n(?=Our |We |The |These |This |In [a-z]+, )"
)
_DIMENSION = re.compile(r"(?<![A-Za-z0-9.])(?:([123])\s*[-‐]?\s*d(?:imensional)?\b|([一二三123])维)", re.I)
_SIZE = str.maketrans("一二三", "123")

_MATH_LINE = re.compile(r"(?m)^[ \t]*\$\$[ \t]*\r?$")
_AXIS_VALUE = re.compile(r"^\$?\d+(?:\.\d+)?[eE]\s*[-−+]\s*\d+\$?\s*\n[^\n.]{1,32}$")
_VENUE = re.compile(
    r"^(?:\d{1,3}(?:st|nd|rd|th)|proceedings of)\b.{0,65}\b(?:conference|symposium|workshop|congress)\b"
    r".{0,120}\b(?:19|20)\d\d\b", re.I,
)
_TABLE_TAIL = re.compile(r"\d+(?:\.\d+)?%\s+\d+(?:\.\d+)?\s+\w{1,3}\s+(?:[-–—]+\s*){2,}[\w-]+$")
_BYLINE = re.compile(
    r"(?:^|\n)[A-Z][^\n]{1,155}\n(?:[A-Z][\w'’-]+[ \t]+){1,3}[A-Z]\.$"
)
_FOLLOW = re.compile(
    r"^(?:this|that|the same|our) (?:approach|procedure|algorithm|operation|method|"
    r"process|calculation|technique|computation|strategy|step|scheme)\b"
    r"|^(?:here,\s*)?we (?:follow|adopt|use|choose) the (?:former|latter)\b|^(?:在此[，,]?)?我们(?:选择|采用)(?:前者|后者)"
    r"|^(?:该|这种|这项|这一步|上述)(?:方法|步骤|算法|操作|过程|策略|计算)", re.I,
)
_REFERENCE = re.compile(r"\b(?:these|those|such|the resulting)\s+([\w-]+)|(?:这些|上述|所得)", re.I)
_QUALIFICATION = re.compile(
    r"^(?:however|except|unless|instead|but|in contrast|only (?:in|for|when)|"
    r"this (?:holds|applies) only)\b|^(?:但|然而|除非|但仅|仅在|相反|例外)", re.I,
)
_SHAPE = re.compile(r"\d+\s*[×x]\s*\d+", re.I)
_GENERIC = frozenset("model method result approach experiment data test train training value".split())


_ABSTRACT_LINE = re.compile(
    r"(?im)^[ \t]*(?:abstract|摘[ \t]*要|\(received[^\n()]{3,90}\b(?:19|20)\d\d"
    r"[^\n()]{1,110}\b(?:accepted|published)\b[^\n()]{1,60}\b(?:19|20)\d\d\))[ \t]*\r?\n[ \t]*",
)
_SECTION_LINE = re.compile(
    r"^(?:Methods|Results|Discussion|Conclusions?|Introduction|Materials and Methods|"
    r"实验方法|研究方法|结果与讨论|引言|结论|"
    r"(?:[A-Z]\. |[0-9]+(?:\.[0-9]+)*\.? )?(?:Network Architecture|Model Architecture|"
    r"Implementation Details|Experimental Setup|Training Details|Evaluation Metrics|Ablation Study|"
    r"(?:Multi-Scale |Hierarchical )?Search Strategy))[ \t]*\r?\n[ \t]*",
)


def requests_front_matter(query: str) -> bool:
    # "Which instrument did the authors use?" asks about the instrument.
    query = re.sub(r"\b(?:did|do|have|will|can|could|would|should) (?:the )?authors?\b", "", query, flags=re.I)
    return bool(re.search(
        r"\b(?:authors?|affiliations?|title|byline|conference|venue|workshop|received|published|"
        r"accepted|publication|e-?mail|contact|correspondence)\b|作者(?:姓名|单位|邮箱|是谁|有哪些|有几|都有谁)|"
        r"谁(?:是|写)|题目|标题|收稿|发表|出版|录用|通讯|邮箱", query, re.I,
    ))


def after_heading(value: str) -> str:
    """Locate the first prose word inside a punctuation span with a standalone heading."""
    if "\n" not in value:
        return value
    marker = _ABSTRACT_LINE.search(value) or _SECTION_LINE.match(value)
    if not marker or BLOCK_BOUNDARY.search(value[:marker.end()]):
        return value
    if marker.start() and "(" not in marker[0] and not re.search(
        r"@|\b(?:published|university|institute|department|conference|laboratory)\b|大学|研究所|学院",
        value[:marker.start()], re.I,
    ):
        return value
    body = value[marker.end():]
    if not re.match(r"(?:[A-Z][a-z]|[\u3400-\u9fff])", body) or not re.search(r"[.?!。！？]", body):
        return value
    return body


def prose_ranges(text: str) -> Iterator[tuple[int, int]]:
    """Split around block markup before punctuation. Keep offsets in the source."""
    start = 0
    if BLOCK_BOUNDARY.search(text):
        fence = ""
        # An overlapping chunk can start with the tail of displayed math.
        # Only infer an initial close when the fragment is recognizably TeX.
        if "$$" in text and (first := _MATH_LINE.search(text)) and (
            re.search(r"\\[a-zA-Z]{2,}|[_^]\{", text[:first.start()].rstrip().rsplit("\n", 1)[-1])
            and not text[:first.start()].rstrip().endswith((".", "!", "?", "。", "！", "？"))
            and len(_MATH_LINE.findall(text)) % 2
        ):
            for m in SENTENCE_SPLIT.finditer(text, 0, first.start()):
                start = m.end()
            yield from _sentences(text, 0, start)
            fence = "$$"
        pos = start
        for line in text[start:].splitlines(keepends=True):
            value = line.strip()
            end = pos + len(line)
            if fence:
                if value.startswith(fence) or (fence in {"-->", "</table>"} and fence in value):
                    fence = ""
                start = end
            elif BLOCK_BOUNDARY.match(value):
                if start < pos:
                    yield from _sentences(text, start, pos)
                start = end
                if value.startswith(("~~~", "\x60\x60\x60")):
                    fence = value[:3]
                elif value.startswith("$$") and "$$" not in value[2:]:
                    fence = "$$"
                elif value.startswith("<!--") and "-->" not in value:
                    fence = "-->"
                elif value.startswith("<table") and "</table>" not in value:
                    fence = "</table>"
            pos = end
    yield from _sentences(text, start, len(text))


# A PDF can attach a superscript footnote to the final punctuation
# after a scientific exponent. A plain decimal ("1.1 This...") is not
# sufficient evidence for a boundary.
_EXPONENT_NOTE = re.compile(
    r"\d[eE][−+-]\d{1,3}\.(?=[1-9]\d?\s+(?:This|These|That|We|In|The)\b)",
)


def cut_by_object(text: str, end: int) -> bool:
    """A figure or display interrupts the sentence, even on a single page."""
    return (end < len(text) and text[end - 1] not in ".?!。！？"
            and text[end:end + 128].lstrip().startswith(("![", "$$", "<table", "\x60\x60\x60", "~~~")))


def _sentences(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    # Asset links are normally standalone blocks. A flattened chunk may
    # place a link after a partial sentence. Never splice across the link.
    if text.find("![", start, end) >= 0:
        for image in re.compile(r"!\[[^\]\n]{0,240}\]\([^()\r\n]{1,1024}\)").finditer(text, start, end):
            yield from _prose(text, start, image.start())
            start = image.end()
    yield from _prose(text, start, end)


def _prose(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    for boundary in SENTENCE_SPLIT.finditer(text, start, end):
        yield from _split_exponent_note(text, start, boundary.start())
        start = boundary.end()
        # A short callout attached to the preceding stop does not measure
        # the next sentence. Keep list items and wrapped quantities intact.
        if (boundary.group().strip(" \t") == "" and text[boundary.start() - 1:boundary.start()] == "."
                and (note := _TRAILING_NOTE.match(text, start, end))):
            start = note.end()
    yield from _split_exponent_note(text, start, end)


def _split_exponent_note(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    for note in _EXPONENT_NOTE.finditer(text, start, end):
        yield start, note.end()
        start = note.end()
    if end > start:
        yield start, end


def dimensions(text: str) -> frozenset[str]:
    """Match an explicit problem dimensionality such as 二维 and 2-D."""
    return frozenset((m[1] or m[2]).translate(_SIZE) for m in _DIMENSION.finditer(text))


def title_or_ticks(sentence: str) -> bool:
    """A period on an author's initial can make the title look like a complete answer."""
    if sentence.count("\n") >= 2 and not sentence.endswith((".", "?", "!", "。")):
        labels = _LEGEND.findall(sentence)
        if len(labels) >= 3 and len(set(labels)) == 1:
            return True
    return bool(_VENUE.search(sentence) or "\n" in sentence and (
        _BYLINE.fullmatch(sentence) or _AXIS_TICKS.search(sentence) or _AXIS_VALUE.fullmatch(sentence)
    ))


def detached_cells(sentence: str) -> bool:
    """A flattened table interrupted by display math can end in the next row label."""
    if "%" not in sentence:
        return False
    if _TABLE_TAIL.search(sentence):
        return True
    return bool("\n" in sentence and sentence.count("%") > 1 and re.search(
        r"(?m)^\s*\$\\(?:math|text|operatorname)", sentence,
    ))


def named_range(sentence: str, names: tuple[str, ...], measures: list[re.Pattern]) -> bool:
    """Require a name and a measured range in the same local clause."""
    if not names or not measures:
        return False
    for clause in re.split(r"[;；:：]|\b(?:but|whereas|while|and)\b", sentence, flags=re.I):
        for match in _RANGE.finditer(clause):
            if not any(m.match(clause, match.end() - 1) for m in measures):
                continue
            before = clause[max(0, match.start() - 76):match.start()]
            if any(re.search(r"(?<![a-z0-9-])" + re.escape(n) + r"(?![a-z0-9-])", before, re.I) for n in names):
                return True
    return False


def adjacent_support(
    left: str, right: str, shared: frozenset[str], requested: frozenset[str], *, adding_left: bool,
) -> bool:
    """Restore the operation, antecedent, or contrasting condition a lead depends on."""
    if dataset_names(left) != dataset_names(right):
        return False
    if not adding_left and re.match(
        r"^this (?:cost|overhead|redundancy|restriction|requirement|limitation) (?:can|may|could) be "
        r"(?:avoided|reduced|removed|relaxed|eliminated)\b|^(?:该|这种)(?:开销|冗余|限制|要求)(?:可|能)", right, re.I,
    ):
        return True
    meaningful = shared - _GENERIC
    if not adding_left and meaningful and _FOLLOW.search(right):
        return True
    if not adding_left and meaningful and _QUALIFICATION.search(right) and not right.lower().startswith("instead of"):
        return True
    if adding_left and meaningful and _SHAPE.search(left) and _REFERENCE.search(right):
        return True
    if len(requested) < 2 or not re.search(r"\d", left) or not re.search(r"\d", right):
        return False
    # The previous sentence can give the duration of the stage that the
    # following sentence only mentions in passing ("following pre-training").
    before, after = settings(left) & requested, settings(right) & requested
    if not (before and after and (after - before if adding_left else before - after)):
        return False
    return bool(meaningful or before & after)


_FIGURE = r"(?:(?<![a-z])fig(?:ure)?\.?|图)[ \t]*"
_CAPTION = re.compile(r"(?m)^[ \t]*(?P<label>(?:\*\*)?" + _FIGURE + r"S?\d{1,3}[a-z]?[.:：．](?:\*\*)?)[ \t]*", re.I)
_ILLUSTRATE = re.compile(
    r"\b(?:illustrate[ds]?|depict(?:s|ed)?|figures?|captions?)\b|图示|图中|图注|示意图", re.I,
)
_BROAD = frozenset("illustrate illustrated illustrates depict depicted depicts caption figure effect show result "
                   "change comparison experiment plot about 图中 图示 影响 展示 图注 比较 变化".split())


_STRUCTURAL_TERMS = frozenset({"architecture", "structure", "composition", "configuration", "架构", "结构", "组成"})
_STRUCTURE = re.compile(
    r"^(?:what|which) (?:is|was) the (?:architecture|structure|composition|configuration) of "
    r"(?:the |our |their )?([\w-]+(?: [\w-]+){1,7})$"
    r"|^(?:这个|该|本研究的)?([\w-]{2,32}(?:网络|系统|模型|模块|单元))(?:的)?(?:架构|结构|组成)(?:是什么|如何|怎样)$", re.I,
)
_COMPONENTS = re.compile(
    r"\s+(?:has|had|comprises|consists of|contains|is composed of|is made up of)\s+"
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|[1-9]\d{0,2}) "
    r"(?:(?!(?:of|in|with|on|at|per|and|or|for|to|from|by|across|than|between) )[\w-]+ ){0,3}"
    r"(?:layers?|components?|branches|blocks?|networks?|modules?|units?|stages?|encoders?|decoders?|heads?)\b"
    r"|\s*(?:由|含有?|包含)(?:[一二两三四五六七八九十]+|[1-9]\d{0,2})(?:个|条|种)?"
    r"[\u4e00-\u9fff]{0,8}(?:层|部分|组件|网络|分支|模块|单元|阶段)", re.I,
)


def describes_structure(part: QuestionPart, sentence: str) -> bool:
    """Prefer components attributed directly to the requested object."""
    if _STRUCTURAL_TERMS.isdisjoint(part.keywords):
        return False
    request = _STRUCTURE.fullmatch(part.text)
    if not request or part.context or re.search(r"[?？…]|\b(?:if|suppose|prior|previous)\b|假如|如果|此前", sentence, re.I):
        return False
    subject = request[1] or request[2]
    prefix = r"^(?:the |our |this )?" if request[1] else r"^(?:该|本研究的|我们提出的)?"
    mention = re.match(prefix + re.escape(subject), sentence, re.I)
    return bool(mention and _COMPONENTS.match(sentence, mention.end()))


def caption_request(parts: list[QuestionPart]) -> list[set[str]]:
    """Leave numbered lookups to the existing exact match path."""
    requests = [terms for p in parts if _ILLUSTRATE.search(p.text)
                if len(terms := {w for w in p.direct if not w.isdecimal()} - _BROAD) >= 2]
    if requests and any(re.search(_FIGURE + r"S?\d", p.text, re.I) for p in parts):
        return []
    return requests


def caption_window(text: str, seen: set[str], requests: list[set[str]]) -> str:
    """Require two specific terms in the caption itself. Keep its printed label."""
    labels = iter(_CAPTION.finditer(text))
    label = next(labels, None)
    if label is None or not requests:
        return ""
    best, score = "", 1
    for a, b in prose_ranges(text):
        while label and label.end() < a:
            label = next(labels, None)
        if not label:
            break
        if not a <= label.end() < b:
            continue
        body = text[label.end():b].strip()
        caption = text[label.start("label"):b].rstrip()
        label = next(labels, None)
        if (len(body) < 10 or len(caption) > MAX_PREVIEW or "\n" in body
                or not body.endswith((".", "?", "!", "。", "？", "！"))
                or " ".join(body.split()) in seen or " ".join(caption.split()) in seen
                or detached_cells(body) or title_or_ticks(body)):
            continue
        words = set(concepts(_words(body)))
        overlap = max(len(terms & words) for terms in requests)
        if overlap > score:
            best, score = caption, overlap
    return best
