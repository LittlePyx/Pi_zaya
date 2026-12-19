"""Local cues for requested settings. Every cue must occur in the supplied passage."""
from __future__ import annotations

import re

from kb.evidence_questions import QuestionPart, local_concepts, settings
from kb.excerpt_boundaries import MAX_PREVIEW, SENTENCE_SPLIT

_RATE_FIELDS = {
    "sampling_rate": r"\bsampling[ -]rates?\b|采样率",
    "frame_rate": r"\bframe[ -]?rates?\b|帧率",
    "bit_rate": r"\bbit[ -]?rates?\b|比特率|(?<![误错编解])码率",
}
_EXPERIMENT_PAIRS = {
    **_RATE_FIELDS,
    "learning": r"\b(?:learning[ -]rate|lr)\b|学习率",
    "batch": r"\b(?:mini[ -]?)?batch(?:[ -]size)?\b|批量|批次",
    "momentum": r"\bmomentum\b|动量",
    "decay": r"\b(?:weight[ -]decay|wd)\b|权重衰减",
    "warmup": r"\bwarm[ -]?up\b|预热",
    "kernel": r"\bkernel(?:[ -]size)?s?\b|卷积核",
    "epoch": r"\bepochs?\b|训练轮数",
    "iteration": r"\b(?:iterations?|steps?)\b|迭代|步数",
}
_FIELDS = {key: re.compile(pattern, re.I) for key, pattern in _EXPERIMENT_PAIRS.items()}
_NEAR_VALUE = re.compile(r"(?:^|(?<=[\s,:(=±]))[+\-−]?\d+(?:[.,]\d+)*(?:\s*[%×±]|[kKMG]?\b)")
_BATCH_STEPS = re.compile(r"\b\d[\d,]*(?:\s*[kKM])?\s+(?:steps?|iterations?|epochs?)\b", re.I)
_NAMED_SET = re.compile(r"(?<![\w-])([A-Z][a-zA-Z0-9-]+)\s+(?:data\s?set|Data\s?[Ss]et|cohort)\b")
_COORDINATED = re.compile(
    r"(?<![\w-])(?:([A-Z][A-Za-z0-9-]+),\s*)?([A-Z][A-Za-z0-9-]+),?\s+(?:and|&)\s+"
    r"([A-Z][A-Za-z0-9-]+)(?=[.,;:!?)]|\s+(?:datasets|data sets|cohorts)\b|$)"
)
_GROUPS = re.compile(r"\b(?:data ?sets|cohorts)\b", re.I)
_SET_HEADING = re.compile(r"(?:^|(?<=[.!?])\s+)([A-Z][\w-]+)\s+(?:[Dd]ata ?[Ss]et|[Cc]ohort)\d{0,2}[.:](?:\s|$)")
_SCHEDULE = re.compile(
    r"\b(?:linear|logarithmic|exponential|polynomial|cosine|stepwise|quadratic|inverse)\s+"
    r"(?:learning[ -]rate\s+)?warm[ -]?up\s+and\s+(?:learning[ -]rate\s+)?decay\b", re.I,
)
_LABEL = re.compile(
    r"\b(?:labell?ed|classified|marked)\s+(?:as\s+)?[“\"']?([a-z\d][\w-]{0,31})\b|"
    r"(?:标注|标记|分类)为[“\"']?([\w-]{1,24})", re.I,
)
_COMPARATOR = re.compile(
    r"(?:\b(?:over|against|compared (?:to|with)|vs\.?)\s+(?:the\s+)?|(?:相比|相对|对比|高于|比)于?\s*)"
    r"([a-z0-9]+(?:[-‐][a-z0-9]+)*)(?![a-z0-9_‐-])", re.I,
)
_REPORTED_CHANGE = re.compile(r"\b(?:gains?|improv(?:ements?|ed|es?))\b|(?:提升|提高)", re.I)
_PERCENT = re.compile(r"\d+(?:\.\d+)?\s*%")
_UNIT = re.compile(r"\d\s*(?:[kKmMuμnG]?(?:Hz|s|pc|m|W)|dB|fps|°[CF])\b")
_CROSS = re.compile(r"\d+\s*[×x]\s*\d+")
_COUNT_CONTRAST = re.compile(r"\b(?:twice|double[sd]?|half|additional|extra|fewer|more)\b|[增减]少|[倍半]", re.I)
_ALTERNATIVE = re.compile(r"\b(?:but|while|versus|whereas|instead|contrast)\b|而|但是|反之", re.I)


# Bare years occur in almost every bibliography. Only count calendar
# language tied to a period, never a citation such as Smith (2018, 2021).
_YEAR = r"(?:19|20)\d{2}"
_PERIOD = re.compile(
    rf"(?<!\w)(?:years?|from|between|through|until|since|ending in|during|in)\s+{_YEAR}\b"
    rf"(?:\s+(?:to|and|until|through)\s+{_YEAR}\b)?"
    rf"|(?<![\w[(]){_YEAR}\s*(?:–|—|-|to|through|至|到)\s*{_YEAR}(?!\d)"
    rf"|{_YEAR}年|\b\d+\s+years?\s+(?:of|for)\b", re.I,
)
_COUNT_YEARS = re.compile(r"(?:多少|几)年|\bhow many years?\b|\bnumber of years?\b", re.I)
_YEARS = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d+)?\s*(?:years?\b|年)", re.I)
_MEASURE_WITH = re.compile(
    r"\b(?:quantif\w*|measur\w*|evaluat\w*)\s+[^.,;:!?]{1,48}?\s+(?:using|by|with|in terms of)\b"
    r"|(?:用|通过|采用).{1,32}(?:衡量|计算|测量|评估)", re.I,
)
_MULTIPLIER = re.compile(
    r"\b(?:twice|double|half|triple|\d+\s+times)\s+(?:the\s+)?(?:number of\s+)?"
    r"(?:measurements?|observations?|samples?|exposures?|readings?)\b|(?:测量|采样).{0,8}(?:加倍|翻倍|减半)", re.I,
)
_RATE_CHANGE = re.compile(
    r"\b(?:reduced?|divided?|decayed|drop(?:ped)?|lower(?:ed)?|halve[ds]?)"
    r"(?:\s+(?:it|(?:the\s+)?(?:learning[ -]rate|lr)))?"
    r"(?:\s+by\s+(?:a\s+factor\s+of\s+)?\d+(?:\.\d+)?)?\s+(?:at|after|every|on)\s*$", re.I,
)
_STEP_SERIES = re.compile(
    r"\b\d+[,.\d]*\s*[kKmM]?\s*(?:,|and|&|/)\s*\d+[,.\d]*\s*[kKmM]?\s+(?:iterations?|steps?|epochs?)\b", re.I,
)
_OUTPUT = re.compile(r"\b(?:ends? with|final|output|followed by|last)\b|最后|输出", re.I)
_OPERATION = re.compile(
    r"\b(?:is|equals?|computed (?:as|by)|given by)\s+(?:simply |defined as )?(?:the )?(?:\w+[- ]?wise )?"
    r"(?:sum|ratio|difference|product|division|quotient|mean|average|square root)\s+(?:of|between)\b", re.I,
)
SPLITS = frozenset({"training", "validation", "test"})


def period_phases(text: str) -> frozenset[str]:
    """A citation in one sentence must not provide a year for the next one."""
    if not _PERIOD.search(text):
        return frozenset()
    return frozenset(phase for clause in re.split(r"[.!?;。；]\s*", text) if _PERIOD.search(clause)
                     for phase in settings(clause) & SPLITS)


def without_references(pattern: re.Pattern, text: str, replacement: str) -> str:
    """Keep years inside a reported data period, still drop figure numbers and references."""
    if ("19" in text or "20" in text) and _PERIOD.search(text):
        spans = [m.span() for m in _PERIOD.finditer(text)]
        return pattern.sub(lambda m: m[0] if m[0].isdigit() and len(m[0]) == 4 and
                           any(a <= m.start() < b for a, b in spans) else replacement, text)
    return pattern.sub(replacement, text)


def dataset_names(text: str) -> set[str]:
    return {m[1] for m in _NAMED_SET.finditer(text)
            if m[1].lower() not in {"the", "on", "each", "this", "that", "our", "test", "training", "validation"}}


def requests_groups(part: QuestionPart) -> bool:
    return bool("dataset" in part.keywords and re.search(
        r"\b(?:which|what)\s+data ?sets\b|哪些数据集", part.text, re.I,
    ))


def group_list(sentence: str) -> set[str]:
    """Possible list members. Page-local labels must confirm their role."""
    if (len(sentence) > MAX_PREVIEW or not (" and " in sentence or " & " in sentence)
            or SENTENCE_SPLIT.search(sentence) or "\n" in sentence):
        return set()
    explicit = dataset_names(sentence)
    if explicit or _GROUPS.search(sentence):
        for match in _COORDINATED.finditer(sentence):
            names = {name for name in match.groups() if name}
            if len(names) >= 2 and len(names | explicit) >= 3:
                return names | explicit
    return set()


def declared_groups(text: str) -> set[str]:
    return dataset_names(text) | {m[1] for m in _SET_HEADING.finditer(text)}


def group_entry(text: str) -> bool:
    names = dataset_names(text)
    return len(names) >= 2 and any(m.start() and m[1] in names for m in _SET_HEADING.finditer(text))


def requested_fields(part: QuestionPart) -> frozenset[str]:
    return frozenset(k for k in _FIELDS if k in part.keywords or (k == "iteration" and "step" in part.keywords)
                     or (k in _RATE_FIELDS and _FIELDS[k].search(part.text)))


def parameter_support(fields: frozenset[str], region: str) -> int:
    """Count distinct requested quantities near a value. This is not a value parser."""
    count = 0
    for key in fields:
        for match in _FIELDS[key].finditer(region):
            if key in _RATE_FIELDS:
                # Do not borrow the number of a neighboring, different rate.
                if _FIELD_VALUE.match(region, match.end()):
                    count += 1
                    break
                continue
            before = region[max(0, match.start()-14):match.start()]
            after = region[match.end():match.end()+32]
            if _NEAR_VALUE.search(after) or (key in {"warmup", "epoch", "iteration"} and _NEAR_VALUE.search(before)):
                count += 1
                break
    return count


_FIELD_VALUE = re.compile(
    r"\s*(?:(?:of|was|is|at|to|set to|equal to|为|设为|[:：=])\s*){0,2}"
    r"(?:[a-zA-Zα-ω][a-zA-Z_]{0,7}\s*=\s*)?(?P<value>[-+−]?\d)", re.I,
)
_COUNT_BEFORE = re.compile(r"\d(?:[.,]\d+)?\s*[kKmM]?\s*$")


def field_value(fields: frozenset[str], sentence: str) -> bool:
    """Use explicit assignments when allocating a scarce numeric answer slot."""
    for key in fields:
        for match in _FIELDS[key].finditer(sentence):
            if _FIELD_VALUE.match(sentence, match.end()):
                return True
            if key in {"epoch", "iteration", "warmup"} and _COUNT_BEFORE.search(sentence[:match.start()]):
                return True
    return False


_FOLLOWING = re.compile(r"^(?:following|as in|according to|based on)\b|^(?:沿用|遵循|按照)", re.I)
_CONFLICT = re.compile(r"\b(?:not|except|but|instead|unlike|rather than|whereas|without)\b|除外|但|而非|不同|没有", re.I)


_FACTOR = re.compile(
    r"\b(?:reduc\w*|decay\w*|decreas\w*)\s+(?:the\s+)?learning[ -]rate\s+by\s+(?:a factor of\s+)?\d", re.I,
)
_METRIC_NAME = re.compile(r"\b[A-Z][A-Z0-9]{1,10}(?:-[A-Z0-9]+)*\b")
_METRIC_INTRO = re.compile(
    r"\bmetrics\b\s*[,:(—-]?\s*(?:(?:(?:are|were)(?:\s+used)?|include|including|such as|namely|i\.e\.|e\.g\.)"
    r"\s*[,:(]?\s*)?$", re.I,
)
_METRIC_ROLE = re.compile(
    r"\s+(?:(?:are|were)\s+(?:used\s+)?)?(?:as\s+)?"
    r"(?:(?:the|our|two|three|four|full-reference|perceptual|image|quality|evaluation)\s+)*metrics\b", re.I,
)
_METRIC_JOIN = re.compile(r"\s*(?:,\s*(?:and\s+)?|and|&|/)\s*", re.I)


def _metric_list(sentence: str) -> bool:
    """Only count a list attached to 'metrics', not nearby device or dataset names."""
    if _CONFLICT.search(sentence) or re.search(r"\b(?:omitted|unreported|unavailable)\b", sentence, re.I):
        return False
    text = re.sub(r"\s*\[\s*\d+[\d,\s–-]*\]", "", sentence)
    names = list(_METRIC_NAME.finditer(text))
    for first, second in zip(names, names[1:]):
        if first[0] == second[0] or not _METRIC_JOIN.fullmatch(text[first.end():second.start()]):
            continue
        if _METRIC_INTRO.search(text[:first.start()]) or _METRIC_ROLE.match(text, second.end()):
            return True
    return False


def specific_detail(part: QuestionPart, words: set[str], sentence: str) -> bool:
    """A positive fused rank is not a BM25 score. Require a concrete local answer as well."""
    if part.conditions - settings(sentence) or not sentence.rstrip().endswith((".", "!", "。", "！")):
        return False
    common = words & part.keywords
    if ("metric" in common and common & {"quality", "perceptual", "fidelity", "evaluation"}
            and re.search(r"哪些|什么|哪几", part.text) and re.search(r"\bmetrics\b", sentence, re.I)):
        return _metric_list(sentence)
    if "reduce" in common and "learning" in common and _FACTOR.search(sentence):
        return True
    fields = requested_fields(part)
    return bool(part.asks_for_value and fields and field_value(fields, sentence)
                and common & {"optimizer", "scheduler", "initial", "default", "decay", "warmup"})


def translated_detail(part: QuestionPart, words: set[str], sentence: str) -> bool:
    """Require two distinct concepts and their answer in one unqualified sentence."""
    if (part.names or part.conditions - settings(sentence) or not sentence.endswith((".", "。"))
            or _CONFLICT.search(sentence) or any(t.isascii() for t in part.direct)
            or sum(bool(words & group) for group in local_concepts(part)) < 2):
        return False
    return specific_detail(part, words, sentence) or complete_settings(requested_fields(part), sentence)


def repeated_assignment(part: QuestionPart, old: str, new: str) -> bool:
    """Require the same parameter, stage, literal value and immediate context."""
    if (not _FOLLOWING.search(old) or _FOLLOWING.search(new) or _CONFLICT.search(old + " " + new)
            or not {"pretraining", "finetuning"} <= part.conditions):
        return False
    stages = settings(old) & part.conditions
    fields = requested_fields(part)
    if len(fields) != 1 or len(stages) != 1 or stages != settings(new) & part.conditions:
        return False
    field = _FIELDS[next(iter(fields))]

    def value(sentence: str) -> list[str]:
        found = [m for key in field.finditer(sentence) if (m := _FIELD_VALUE.match(sentence, key.end()))]
        if len(found) != 1:
            return []
        # Preserve signs, units, decimals and an immediate duration.
        return re.findall(
            r"[+\-−]?\d+(?:[.,]\d+)*|[\w-]+|\S", sentence[found[0].start("value"):],
        )[:6]

    left = value(old)
    return len(left) == 6 and left == value(new)


def complete_settings(fields: frozenset[str], text: str) -> bool:
    """An explicit value for every requested field, all in one short statement."""
    return bool(len(fields) >= 2 and len(text) <= MAX_PREVIEW
                and re.match(r"^(?:We |Our |我们|本实验)", text, re.I)
                and not _CONFLICT.search(text)
                and all(field_value(frozenset({key}), text) for key in fields))


def direct_multiplier(part: QuestionPart, region: str) -> bool:
    return ("measure" in part.keywords and "additional" in part.keywords
            and bool(_MULTIPLIER.search(region)))


_ASK_DATASETS = re.compile(
    r"\b(?:which|what)\b[^?!.]{0,65}\bdata ?sets\b|哪(?:些|几|两)[^。？]{0,26}(?:数据集|训练集|测试集|评估集)", re.I,
)
_DATA_LIST = re.compile(r"\bdata ?sets\b.{0,48}?(?:[:：]|\binclud(?:e|es|ing)\b|\bnamely\b|\bsuch as\b)", re.I)
_MEMBER = re.compile(r"(?:^|,\s*(?:and\s+)?|\band\s+)(?:the\s+)?([A-Z][A-Za-z0-9-]+)\b")
_SUBSET_COUNT = re.compile(r"\b\d[\d,]*\s+(training|test|validation)\s+(?:images|pairs|samples|examples|instances)\b", re.I)
_SPLIT_DATA = re.compile(r"\b(?:split|divide[ds]?|partition(?:ed)?)\b|划分|拆分|分配", re.I)


def _dataset_detail(part: QuestionPart, common: frozenset[str], sentence: str) -> bool:
    """Distinguish an explicit list or split from a generic dataset mention."""
    if not common or len(common) < 2 and "dataset" not in common:
        return False
    if "dataset" in common and _ASK_DATASETS.search(part.text):
        if listing := _DATA_LIST.search(sentence):
            members = _MEMBER.findall(sentence[listing.end():].strip())
            if len(set(members)) >= 2:
                return True
    if len(common) < 2:
        return False
    if "split" in part.keywords or _SPLIT_DATA.search(part.text):
        if _SPLIT_DATA.search(sentence) and len(_PERCENT.findall(sentence)) >= 2:
            return True
    return (bool(common & {"dataset", "subset", "train", "synthetic", "validation", "test", "real"})
            and bool(re.search(r"\b(?:size|count|how many)\b|规模|多少|数量", part.text, re.I))
            and len(set(_SUBSET_COUNT.findall(sentence.lower()))) >= 2)


def detail_bonus(part: QuestionPart, common: frozenset[str], region: str) -> int:
    """Give locality and distinguishing actions more weight than a repeated model name."""
    score = 5 if _dataset_detail(part, common, region) else 0
    if ("component" in common and "组件" in part.text and part.names and common.intersection(part.names)
            and re.search(r"\b(?:comprises?|consists? of|includes?|contains?)\b.{0,45}\bcomponents\b", region, re.I)
            and (":" in region or " and " in region)):
        score += 3
    if "year" in part.keywords and _COUNT_YEARS.search(part.text):
        if _YEARS.search(region) and common - {"year"}:
            score += 6
    elif "year" in part.keywords and common and _PERIOD.search(region):
        phases = period_phases(region)
        if part.conditions & phases:
            score += 4 + 2 * len(phases)
        elif not part.conditions & SPLITS and common - {"year", "data"}:
            score += 4
    if "approximation" in common and (part.conditions & settings(region) or "quantizer" in common):
        score += 3
    if "minibatch" in common and _NEAR_VALUE.search(region):
        score += 2
        if "crop" in common and _CROSS.search(region):
            score += 4
    if len(common) >= 2 and common & {"measure", "quantify"} and (action := _MEASURE_WITH.search(region)):
        # The measured object must occur between the verb and the instrument,
        # not in a different clause about an unrelated quantity.
        targets = common - {"measure", "quantify", "experiment", "image", "evaluation", "test"}
        if any(term in action[0].casefold().split() for term in targets):
            score += 5
    if "iteration" in common and (series := _STEP_SERIES.search(region)):
        score += 4
        # A list of inspection steps need not describe a rate change.
        if ({"learning", "rate"} <= common and part.keywords & {"decay", "reduce"}
                and not SENTENCE_SPLIT.search(region) and _FIELDS["learning"].search(region[:series.start()])
                and _RATE_CHANGE.search(region[:series.start()])):
            score += 2
    if common & {"logit", "softmax", "classification"} and _OUTPUT.search(region):
        score += 6 if "softmax" in common or "logit" in common else 1
    if len(common) >= 2 and (relation := _OPERATION.search(region)):
        prefix = re.split(r"[.!?;。；]", region[:relation.start()])[-1]
        if any(w in prefix.casefold().split() for w in common):
            score += 5
    if "dataset" in common:
        names = dataset_names(region)
        score += 2 * min(2, len(names))
        # Prefer an actual list of the experimental groups over a heading
        # about results for a subset. The second name must start a new entry.
        if len(names) >= 2 and requests_groups(part) and group_entry(region):
            score += 4
    if "corpus" in common and "pretraining" in common:
        score += 3
    if {"pretraining", "finetuning"} <= part.conditions and "batch" in common and _BATCH_STEPS.search(region):
        score += 3
    if "random" in common and _PERCENT.search(region):
        score += 3
        # When asked how examples are generated, a pair of explicit
        # assignments distinguishes the actual labels from a restatement.
        if (len(common) >= 2 and part.keywords & {"negative", "label", "positive"}
                and len(_PERCENT.findall(region)) >= 2
                and len({(a or b).casefold() for a, b in _LABEL.findall(region)}) >= 2):
            score += 5
    if "saturation" in common and ("kernel" in common or _CROSS.search(region)):
        score += 4 + 3 * bool(_CROSS.search(region))
    if "improvement" in part.keywords and len(common) >= 2:
        if _PERCENT.search(region):
            score += 3
        # "Gain" alone can mean an instrument setting. Require a measured
        # change against the exact baseline named in this question.
        if (len(part.names) >= 2 and set(part.names) <= common
                and not SENTENCE_SPLIT.search(region.rstrip(" 。！？"))
                and _REPORTED_CHANGE.search(region) and re.search(r"\d+\.\d+|\d\s*%", region)
                and len(_NEAR_VALUE.findall(region)) < 6
                and (baseline := _COMPARATOR.findall(part.text.casefold()))
                and len(baseline) == 1 and baseline[0] in part.names
                and _COMPARATOR.findall(region.casefold()) == baseline):
            score += 3
    if len(common) >= 2 and common & {"peak", "maximum", "minimum", "improvement", "gain", "advantage"} and _UNIT.search(region):
        score += 3
    if "alternate" in common and len(common) >= 2:
        score += 3 + 2 * ("order" in part.keywords)
    if common & {"illumination", "light"} and len(_UNIT.findall(region)) >= 2:
        score += 4
    if "measurement" in part.keywords or "measure" in part.keywords:
        if ("measure" in common and _COUNT_CONTRAST.search(region)
                and ({"positive", "negative", "require"} & common or "additional" in part.keywords)):
            score += 3 + 6 * bool(_MULTIPLIER.search(region))
    if "optimized" in common and _NEAR_VALUE.search(region):
        score += 2
    if "warmup" in common and "decay" in common:
        score += 3
        # A shared schedule describes both operations. A step count and
        # an unrelated weight decay do not establish the shape of either.
        if not part.quantity and re.search(r"\bhow\b|如何|怎样", part.text, re.I) and _SCHEDULE.search(region):
            score += 5
    if "merge" in common and "feature" in common and _CROSS.search(region):
        score += 3
    if "removal" in part.keywords and common.intersection({"subtracted", "mitigate", "mitigation"}):
        score += 2
    if "cyclic" in common and "shift" in common:
        score += 2
    if "moment" in common and "correction" in common and re.search(r"=|←|→", region):
        score += 3
    if part.conditions & {"rated", "actual"} and _ALTERNATIVE.search(region) and len(_UNIT.findall(region)) > 1:
        score += 3
    return score
