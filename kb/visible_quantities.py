"""Literal quantities in one visible sentence. This does not establish entailment."""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

from kb.evidence_fields import _FIELDS, requested_fields
from kb.evidence_questions import DIMENSIONS, QuestionPart, _CASE_UNIT, _MEASURE_TYPES, _words, settings
from kb.render_computation_cache import memoize_render_computation


# Keep signs, thousands separators and exponents in one token. Neither a
# model identifier nor the tail of a number can supply an independent value.
_NUMBER = re.compile(
    r"(?<![a-zA-Z0-9_.+−-])(?P<number>[+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+−-]?\d{1,4})?)(?!\d|[.,]\d|[eE][+−-]?\d)"
)
_UNIT = re.compile(
    r"\$?\s*(%|‰|" + _CASE_UNIT.pattern + r"|[fpnμµum]?s|[nμµumck]?m|°[CF]|K|dBm?|fps|kelvin|摄氏度|[kMG]?pc|ly|AU|"
    r"[kmunμµ]?g|[kμµnu]?W|[μµnu]?V|milliseconds?|seconds?|microseconds?|minutes?|hours?|percent|毫秒|微秒|秒|纳米|微米|千赫兹|赫兹)(?![a-zA-Z0-9_])"
)
_ALIASES = {
    "milliseconds": "ms", "millisecond": "ms", "毫秒": "ms", "seconds": "s", "second": "s", "秒": "s",
    "microsecond": "μs", "microseconds": "μs", "us": "μs", "微秒": "μs", "纳米": "nm", "微米": "μm",
    "千赫兹": "kHz", "赫兹": "Hz", "KHz": "kHz", "percent": "%",
}
_POWER = re.compile(
    r"(?<=\d)\s*(?:×|\\times)\s*10\s*\^\s*(?:\{([+−-]?\d{1,4})\}|([+−-]?\d{1,4})(?!\d))"
)
_EXPONENT = re.compile(r"(?<=\d)[eE]\^\{([+−-]?\d{1,4})\}|(?<![\w.])10\^\{([+−-]?\d{1,4})\}")
_NONSCALAR = re.compile(r"\$?\s*(?:[-–—−~至到/]\s*\d|[×±]|\\times|\\pm|\^|\b(?:to|or)\s+\d)", re.I)
_BOUND = re.compile(r"(?:[<>≤≥≈~±×/]|约|至少|至多|超过|\b(?:about|at least|at most|up to|approximately))\s*$", re.I)
# Match only explicit assignments. A short distance alone can connect two
# different parameters in a list. Use the same field names as retrieval.
_LABELS = {
    **_FIELDS,
    "batch": re.compile(r"\b(?:mini[ -]?)?batch(?:[ -]size)?\b|批(?:量|次)(?:大小)?", re.I),
    "latency": re.compile(r"\b(?:latency|delay)\b|延迟|时延", re.I),
    "frequency": re.compile(r"\bfrequency\b|频率", re.I),
    "wavelength": re.compile(r"\bwavelength\b|波长", re.I),
    "temperature": re.compile(r"\btemperature\b|温度", re.I),
    "accuracy": re.compile(r"\baccuracy\b|准确率", re.I),
    "power": re.compile(r"\bpower\b|功率", re.I),
    "voltage": re.compile(r"\bvoltage\b|电压", re.I),
    "exposure": re.compile(r"\bexposure time\b|曝光时间", re.I),
    "offset": re.compile(r"\boffset\b|偏移量?", re.I),
}
_LINK = re.compile(
    r"\s*(?:estimate\s+|\$\\?[a-zA-Z]+(?:_\d+)?\$\s+|"
    r"(?:of|at|for) (?:the|these|those|our|each) (?:[a-zA-Z-]+\s+){0,2}[a-zA-Z-]+\s*)?"
    r"(?:(?:of|was|were|is|are|at|as|to|reached|set to|given as|reported as|equal to|equals?|为|是|设为|[:：=])\s*){0,2}"
    r"(?:\$?\\?[a-zA-Zα-ω][a-zA-Z_]{0,7}\s*=\s*)?\$?\s*", re.I,
)
_COUNT = re.compile(r"\s*(epochs?|iterations?|steps?|轮|步)(?![a-zA-Z])", re.I)
_AS_BATCH = re.compile(r"\s+(?:[a-z]+ )?as (?:the )?batch size\b", re.I)
_BREAK = re.compile(r"[;，；]|,(?!\d)|\b(?:and|but|while|whereas)\b|而|但是", re.I)
_PHASE_GROUPS = (
    {"pretraining", "finetuning", "training", "inference", "test", "validation"},
    {"initial", "optimized"}, {"rated", "actual"},
)


@dataclass(frozen=True)
class _Quantity:
    value: Decimal
    unit: str
    field: str
    position: int
    qualified: bool


@memoize_render_computation
def _quantities(text: str) -> tuple[_Quantity, ...]:
    numbers = list(_NUMBER.finditer(text))
    if not numbers:
        return ()
    labels = {m.end(): key for key, pattern in _LABELS.items() for m in pattern.finditer(text)}
    parallel = re.search(r"\brespectively\b|分别", text, re.I)
    result = []
    for match in numbers:
        raw = match["number"].replace(",", "").replace("−", "-")
        unit = _UNIT.match(text, match.end())
        if not unit and re.match(r"[a-zA-Z_]", text[match.end():match.end() + 1]):
            continue
        symbol = unit[1].replace("µ", "μ") if unit else ""
        end = max((p for p in labels if p <= match.start()), default=0)
        link = text[end:match.start()] if end and match.start() - end <= 40 else None
        field = labels[end] if link is not None and _LINK.fullmatch(link) else ""
        if not field and unit and link is not None and link.strip() in {"(", "（", ",", "，"}:
            field = labels[end]
        if not field and (count := _COUNT.match(text, match.end())):
            field = "epoch" if count[1].lower().startswith(("epoch", "轮")) else "iteration"
        if not field and _AS_BATCH.match(text, match.end()):
            field = "batch"
        suffix = unit.end() if unit else match.end()
        # A later "respectively" can describe a different list. Leave
        # singular assignments intact, but do not guess a column order.
        ambiguous = parallel and not (field and re.search(r"\b(?:is|was)\b", link or "", re.I))
        qualified = bool(ambiguous or _NONSCALAR.match(text, suffix) or _BOUND.search(text[:match.start()]))
        result.append(_Quantity(Decimal(raw), _ALIASES.get(symbol, symbol), field, match.start(), qualified))
    return tuple(result)


def _clause(sentence: str, position: int) -> str:
    cuts = list(_BREAK.finditer(sentence, 0, position))
    start = cuts[-1].end() if cuts else 0
    if cuts and cuts[-1][0] in {",", "，"}:
        prefix = cuts[-2].end() if len(cuts) > 1 else 0
        # Keep "For pre-training, ..." but not an earlier numeric result.
        if not re.search(r"\d", sentence[prefix:start]):
            start = prefix
    stop = _BREAK.search(sentence, position)
    return sentence[start:stop.start() if stop else None]


def _same_context(part: QuestionPart, sentence: str, position: int, repeated: bool) -> bool:
    if not part.conditions and not repeated:
        return True
    clause = _clause(sentence, position)
    phases = settings(sentence)
    for group in _PHASE_GROUPS:
        wanted = part.conditions & group
        if wanted and (phases & group) - wanted and settings(clause) & group != wanted:
            return False
    if repeated:
        # If a field has different values, a subject or modifier from the
        # other clause cannot identify this one. Ignore the digits themselves.
        shared = {term for term in part.terms if term.isalpha()} & set(_words(sentence))
        if shared - set(_words(clause)):
            return False
    return True


def _scientific(text: str) -> str:
    text = _POWER.sub(lambda m: "e" + (m[1] or m[2]), text.replace(r"\%", "%"))
    return _EXPONENT.sub(lambda m: "e" + m[1] if m[1] else "1e" + m[2], text)


_FIELD_UNITS = {k: pattern for names, pattern in _MEASURE_TYPES for k in names & DIMENSIONS}


def _assignment_issue(
    part: QuestionPart, text: str, observed: tuple[_Quantity, ...], field: str, target: _Quantity | None,
) -> str:
    candidates = [q for q in observed if (not field or q.field == field) and (not target or q.value == target.value)]
    if not candidates:
        return "value"
    if target and target.unit:
        candidates = [q for q in candidates if q.unit == target.unit]
    elif pattern := _FIELD_UNITS.get(field):
        # Units elsewhere in the same sentence cannot validate this measurement.
        candidates = [q for q in candidates if q.unit and pattern.search(f"{q.value} {q.unit}")]
    elif target:
        candidates = [q for q in candidates if q.unit not in {"%", "‰", "K"}]
    if not candidates:
        return "unit"
    repeated = bool(field) and len({(q.value, q.unit) for q in observed if q.field == field}) > 1
    candidates = [q for q in candidates if _same_context(part, text, q.position, repeated)]
    if not candidates:
        return "condition"
    if (target and target.qualified) or all(q.qualified for q in candidates):
        return "qualification"
    return ""


def quantity_issue(part: QuestionPart, text: str, *, has_number: bool) -> str:
    """Check explicit quantities and requested settings without pooling separate assignments."""
    if not part.asks_for_value and not re.search(r"\d", part.text):
        return ""
    text = _scientific(text)
    expected = _quantities(_scientific(part.text))
    observed = _quantities(text)
    if part.asks_for_value and not has_number and not observed:
        return "value"
    fields = requested_fields(part) if part.asks_for_value else frozenset()
    if (part.asks_for_value and not expected) or (len(expected) == 1 and not expected[0].field):
        fields = fields | {key for key, label in _LABELS.items() if key not in _FIELDS and label.search(part.text)}
    remaining = set(fields)
    for target in expected:
        field = target.field
        if not field and len(expected) == len(fields) == 1:
            field, = fields
        if issue := _assignment_issue(part, text, observed, field, target):
            return issue
        remaining.discard(field)
    for field in sorted(remaining):
        if issue := _assignment_issue(part, text, observed, field, None):
            return issue
    for kinds, pattern in _MEASURE_TYPES:
        if DIMENSIONS & kinds & part.keywords and not pattern.search(text):
            if not any(q.unit and pattern.search(f"{q.value} {q.unit}") for q in observed):
                return "unit"
    return ""
