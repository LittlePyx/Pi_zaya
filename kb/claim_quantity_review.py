"""Conservative checks for exact counts and durations outside the metric guard."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal

from kb.numeric_condition_guard import exact_duration_seconds

_SMALL = dict(enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
))
_VALUES = {name: value for value, name in _SMALL.items()}
_VALUES.update({name: 10 * i for i, name in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)})
_SCALE = {"hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9, "trillion": 10**12}
_DIGITS = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_WORD = "(?:" + "|".join(_VALUES) + ")"
_EN_NUMBER = rf"(?:{_DIGITS}|{_WORD}(?:[- ]{_WORD})?)(?:\s+(?:{'|'.join(_SCALE)}))?"
_COUNT = re.compile(
    rf"(?<![A-Za-z0-9_.-])(?P<exact>(?:exactly|precisely|a\s+total\s+of)\s+)?(?P<n>{_EN_NUMBER})"
    r"[\s-]+(?:(?:raw|rgb|training|trainable|input|output|video|image|test|validation|independent)\s+){0,3}"
    r"(?P<unit>frames?|images?|tokens?|parameters?|layers?|participants?|subjects?|samples?|trials?|"
    r"datasets?|iterations?|steps?|epochs?|sensors?|measurements?|pixels?|channels?|classes|devices?|particles?|photons?|electrons?|atoms?|molecules?)\b", re.I,
)
_ZH_NUMBER = r"(?:[零〇一二两三四五六七八九十百千万亿\d]+)"
_ZH_EXACT = re.compile(rf"(?:恰好|正好|精确为|固定为|总计|共计)(?:使用|包含|采用|需要|有|为)?\s*({_ZH_NUMBER})(?![.．]\d)")
_ZH_DIGITS = {char: i for i, char in enumerate("零一二三四五六七八九")}
_ZH_DIGITS.update({"两": 2, "〇": 0})
_ZH_SCALE = {"十": 10, "百": 100, "千": 1000, "万": 10**4, "亿": 10**8}
_TEMPERATURE = re.compile(
    rf"(?<![A-Za-z0-9_.])([+−-]?{_DIGITS})\s*(K|kelvins?|开尔文|°\s*[Cc]|摄氏度|degrees? Celsius)(?![A-Za-z0-9])"
)
_BOUND = re.compile(r"(?:about|approximately|at least|at most|more than|less than|under|over|[~≈<>≥≤]|约|至少|至多|超过)\s*$", re.I)


def _number(text: str) -> Decimal:
    words = text.casefold().replace(",", "").replace("-", " ").split()
    scale = _SCALE.get(words[-1], 1)
    if scale != 1:
        words.pop()
    if words[0][0].isdigit():
        return Decimal(words[0]) * scale
    return Decimal(sum(_VALUES[w] for w in words) * scale)


def _chinese_number(text: str) -> int:
    total = section = n = 0
    for char in text:
        if char in _ZH_SCALE:
            scale = _ZH_SCALE[char]
            if scale < 10_000:
                section += (n or 1) * scale
            else:
                total += (section + n) * scale
                section = 0
            n = 0
        else:
            n = n * 10 + (_ZH_DIGITS[char] if char in _ZH_DIGITS else int(char))
    return total + section + n


def _temperatures(text: str) -> set[Decimal]:
    """Absolute temperature in kelvin. Do not treat a change as an absolute value."""
    result = set()
    for item in _TEMPERATURE.finditer(text):
        prefix = text[max(0, item.start() - 28):item.start()]
        if _BOUND.search(prefix) or re.search(r"\bby\s*$|(?:差|升高|下降|降低|增加|减少|Δ)\s*$", prefix, re.I):
            continue
        number = Decimal(item[1].replace(",", "").replace("−", "-"))
        result.add(number if item[2] in {"K", "kelvin", "kelvins", "开尔文"} else number + Decimal("273.15"))
    return result


# Compare quantities in an otherwise identical passage, including a reported
# maximum ("up to") or a dimensionless value. Changing the wording, converting
# a unit or dropping a condition must not create a match across passages.
_LITERAL_VALUE = re.compile(rf"(?<![A-Za-z0-9_.+-])([+-]?{_DIGITS})(?!\d|[.,]\d)")
_NON_EXACT = re.compile(
    r"(?:[~≈<>≥≤±]|约|大约|至少|至多|小于|大于|超过|不足|不超过|图|表|第|公式|"
    r"\b(?:about|approximately|around|roughly|at least|at most|less than|more than|under|over|"
    r"fig(?:ure)?|table|eq(?:uation)?|section|appendix)\.?)\s*$", re.I,
)


def copied_value_changed(claim: str, passages: list[str]) -> bool:
    """Flag a literal numeric substitution. A veto requests review, not a contradiction label."""
    def normalize(text: str) -> str:
        text = unicodedata.normalize("NFKC", text).replace("−", "-")
        return " ".join(text.split())

    if not claim or len(claim) > 800 or not any(c.isdigit() for c in claim):
        return False
    text = normalize(claim).strip(" .。!?！？“”\"")
    if len(re.findall(r"[A-Za-z]{2,}|[\u4e00-\u9fff]", text)) < 3:
        return False
    # Compare each bound passage on its own. No interpolation across citations.
    citations = [normalize(p) for p in passages]
    for number in _LITERAL_VALUE.finditer(text):
        before, after = text[:number.start()], text[number.end():]
        if _NON_EXACT.search(before) or before.endswith(("[", "(")):
            continue
        # Both sides of this number are escaped literals in the expression
        # below. Avoid compiling long one-off patterns with no possible match.
        if not any(before in part and after in part for part in citations):
            continue
        # Do not compare the mantissa of scientific notation, an unlabeled
        # ratio against a percentage, or dB against dBm.
        end = r"(?![A-Za-z0-9_]|[.,]\d)" if after else r"(?![A-Za-z0-9_]|\s*[%‰×])"
        pattern = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(before) + _LITERAL_VALUE.pattern + re.escape(after) + end)
        expected = Decimal(number[1].replace(",", ""))
        values = {Decimal(m[1].replace(",", "")) for p in citations for m in pattern.finditer(p)}
        if values and expected not in values:
            return True
    return False


def exact_quantity_unverified(claim: str, evidence: str) -> bool:
    """Flag a missing exact value; do not infer a contradictory value from silence."""
    claim, evidence = (unicodedata.normalize("NFKC", t) for t in (claim, evidence))
    temperatures = _temperatures(claim)
    if temperatures and not temperatures.issubset(_temperatures(evidence)):
        return True
    durations = exact_duration_seconds(claim)
    if durations and not durations.issubset(exact_duration_seconds(evidence)):
        return True
    for count in _COUNT.finditer(claim):
        if _BOUND.search(claim[max(0, count.start() - 24):count.start()]):
            continue
        unit = count["unit"].lower().rstrip("s")
        candidates = [_number(m["n"]) for m in _COUNT.finditer(evidence) if m["unit"].lower().rstrip("s") == unit]
        if (count["exact"] or candidates) and _number(count["n"]) not in candidates:
            return True
    for exact in _ZH_EXACT.finditer(claim):
        number = _chinese_number(exact[1])
        if any(number == _chinese_number(m[0]) for m in re.finditer(_ZH_NUMBER, evidence)):
            continue
        if not any(number == _number(m[0]) for m in re.finditer(rf"(?<![A-Za-z0-9_.]){_EN_NUMBER}(?![A-Za-z0-9])", evidence, re.I)):
            return True
    return False


# Specific identifiers and ordered groups form anchors independent of a paper's
# terminology. Only flag cross-assignments when at least two groups are shared.
_GROUP = re.compile(
    r"\b(?i:group|condition|cohort|arm|dataset|trial|case|setting|sample|variant)\s+[A-Z0-9][A-Za-z0-9_-]{0,15}\b"
    r"|\b(?i:(?:every\s+)?(?:first|second|third|fourth|fifth|last|other|remaining|\d+(?:st|nd|rd|th))\s+"
    r"(?:group|condition|cohort|arm|trial|case|layer|stage|batch|sample|phase)s?)\b"
    r"|(?:第[一二三四五六七八九十\d]+|其余|剩余|其他)(?:组|批|层|阶段)|[A-Z]组"
)
_VALUE = re.compile(rf"(?<![a-zA-Z0-9_.]){_DIGITS}(?![a-zA-Z0-9])")


def _assigned_numbers(text: str) -> dict[str, set[Decimal]]:
    assignments: dict[str, set[Decimal]] = {}
    for clause in re.split(r"[;；。!?\n]|\.(?=\s)", text):
        anchors = list(_GROUP.finditer(clause))
        for i, anchor in enumerate(anchors):
            end = anchors[i + 1].start() if i + 1 < len(anchors) else len(clause)
            key = re.sub(r"^remaining\b", "other", anchor[0].lower())
            key = re.sub(r"^(?:其余|剩余)", "其他", key)
            values = {_number(m[0]) for m in _VALUE.finditer(clause[anchor.end():end])}
            if values:
                assignments.setdefault(key, set()).update(values)
    return assignments


def quantities_swap_conditions(claim: str, evidence: str) -> bool:
    """Reject values exchanged across two named groups, even if both occur."""
    if not _GROUP.search(claim):
        return False
    expected = _assigned_numbers(claim)
    if len(expected) < 2:
        return False
    actual = _assigned_numbers(evidence)
    shared = actual.keys() & expected.keys()
    for key in shared:
        missing = expected[key] - actual[key]
        if not missing:
            continue
        for other in shared - {key}:
            if missing & actual[other] and (expected[other] - actual[other]) & actual[key]:
                return True
    return False
