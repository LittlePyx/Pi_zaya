"""Reserve a citation for a distinct, sentence-local match in a single paper."""
from __future__ import annotations

import re
from dataclasses import dataclass

from kb.chinese_method_evidence import method_targets
from kb.evidence_excerpt_cues import bibliography_fragment, fixed_selection, ranking_body
from kb.evidence_page_spans import PageSpan
from kb.evidence_questions import QuestionPart, _words, concepts, question_parts, settings
from kb.excerpt_boundaries import BLOCK_BOUNDARY, MAX_PREVIEW, SENTENCE_SPLIT, numbered_labels, single_page
from kb.render_computation_cache import memoize_render_computation

# One cue in Chinese must have its English counterpart in the same sentence
# as the requested subject. A bare identifier in a table does not qualify.
_RELATIONS = (
    (r"原因", r"\b(?:because|since|as|due to|instead of|attribut\w* to|reason|result of)\b"),
    (r"提升|改善|超过|高于|优于|效果|表现|降低|下降|损失多少|排名|差多少",
     r"\b(?:improv\w+|outperform\w*|boost\w*|gain\w*|decreas\w+|drop\w*|fall\w*|worse|better|higher|lower)\b"),
    (r"采用|使用|实现|选用|选了|选取", r"\bwe (?:\w+ly )?(?:use[ds]?|adopt\w*|employ\w*|implement\w*|"
     r"apply|applied|select\w*|choose|chose)\b"),
    (r"评估|评价|测试|衡量", r"\b(?:evaluat\w+|measur\w+|test(?:ed|ing)?|metric\w*)\b"),
)
_QUESTION = re.compile(r"(?P<why>为什么|为何)|哪|几种|什么|如何|怎样|多少")
_REASON = re.compile(r"\b(?:because|since|due to|instead of|attribut\w* to|reason|result of)\b|"
                     r"\bas\s+(?!a\b|an\b|the\b)[\w-]+\s+(?:is|was|are|were|requires?|has|have)\b", re.I)
_RULES = tuple((re.compile(a), re.compile(b, re.I)) for a, b in _RELATIONS)
_SKIP = re.compile(r"^(?:fig(?:ure)?|table|tab)\.?\s*\d|\b(?:may not|not|never|neither|would|could be|"
                   r"future work|prior work|without|cannot|no|et al|unlikely)\b", re.I)
_DB = re.compile(r"\d\s*dB\b", re.I)
_DEVICE = re.compile(
    r"\b(?:[A-Z]{1,6}[ -]?\d{2,5}\w*|(?:NVIDIA|AMD|Intel)\s+\d{3,5}\w*)"
    r"(?:\s+\d+\s*[GM]B)?\s+(GPU|CPU)s?\b"
)
_HARDWARE_ASK = re.compile(
    r"(?P<count>几[块台个张]|多少[块台个张]?)(?:什么型号的?)?\s*(?P<kind>GPU|CPU)"
    r"|(?:哪[款种些个台]|什么型号的?)\s*(?P<model>GPU|CPU)", re.I,
)
_DEVICE_COUNT = re.compile(
    r"\b(?:one|single|two|three|four|five|six|seven|eight|[1-9]\d?)\s+"
    r"(?:(?:NVIDIA|AMD|Intel|GeForce|Tesla|Quadro|Radeon)[ -]+){0,3}$", re.I,
)
_DEVICE_USE = re.compile(
    r"\b(?:train(?:ed|ing)?|run|ran|conducted|performed|implemented|use[ds]?)\b[^,;:.]{0,72}"
    r"\b(?:with|on|using)\s*$|\buse[ds]?\s*$", re.I,
)
_TRAINER = re.compile(
    r"\b(?:adamw?|sgd|rmsprop|adagrad|adadelta)\b.{0,60}\boptimizer\b|"
    r"\boptimizer\b.{0,40}\b(?:adamw?|sgd|rmsprop|adagrad|adadelta)\b", re.I,
)
_RATE = re.compile(r"\blearning rate\b(?:\s+(?:is|was|of|set|to|at|fixed|=)){0,5}\s*\d", re.I)
_VALUE = re.compile(r"(?<![\w\[])\d+(?:[.×]\d+)*\s*(?:%|dB\b|[GM]B\b|[a-z]{2,}\b)", re.I)


def _device_matches(
    device: re.Match, sentence: str, names: tuple[re.Pattern, ...], phases: frozenset[str],
) -> bool:
    kind = (device["kind"] or device["model"]).upper()
    model = _DEVICE.search(sentence)
    if not device["count"]:
        # The authors may explain why they used one device over another.
        return bool(any(m[1] == kind for m in _DEVICE.finditer(sentence)) and re.search(
            r"\b(?:run|conducted|performed|use[ds]?|trained)\b", sentence, re.I,
        ))
    if (not model or model[1] != kind or len(re.findall(r"\b(?:GPU|CPU)s?\b", sentence, re.I)) != 1
            or re.match(r"(?:[GMT]B|VRAM|RAM)\b", model[0], re.I)):
        return False
    # Count, optional vendor, model and processor form a single noun phrase.
    # Training in another clause cannot license test hardware here.
    before = sentence[:model.start()]
    count = _DEVICE_COUNT.search(before)
    if not count or not _DEVICE_USE.search(before[:count.start()]):
        return False
    plural = count[0].split()[0].lower() not in {"1", "one", "single"}
    if model[0].endswith("s") != plural:
        return False
    clause = re.split(r"[,;:]|\b(?:whereas|while|but|then)\b|\band\s+(?=(?:we\s+)?(?:train|test|run|use))", before, flags=re.I)[-1]
    if "training" in phases and re.search(
        r"\b(?:testing|test|inference|evaluat\w*|benchmark\w*|validation)\b", sentence, re.I,
    ):
        return False
    # A device count cannot borrow its model name from another clause.
    subjects = [name for name in names if not name.fullmatch(kind)]
    return not phases - settings(clause) and all(name.search(clause) for name in subjects)


@dataclass(frozen=True)
class AnswerSlot:
    text: str
    part: QuestionPart
    names: tuple[re.Pattern, ...]
    conflicts: tuple[re.Pattern, ...]
    keywords: frozenset[str]
    phases: frozenset[str]
    relations: tuple[re.Pattern, ...]

    def score(self, sentence: str) -> float:
        return 5.0 if self.matches(sentence) else 0.0

    def matches(self, sentence: str) -> bool:
        if (not 25 <= len(sentence) <= MAX_PREVIEW or not sentence.endswith(".")
                or any(not name.search(sentence) for name in self.names)
                or any(name.search(sentence) for name in self.conflicts)
                or BLOCK_BOUNDARY.search(sentence) or SENTENCE_SPLIT.search(sentence)
                or _SKIP.search(sentence) or bibliography_fragment(sentence)):
            return False
        if "优化器" in self.text and "学习率" in self.text:
            # A named optimizer plus its explicit learning rate describes
            # training. It cannot establish a requested initial/final phase.
            return bool(_TRAINER.search(sentence) and _RATE.search(sentence)
                        and not self.phases - settings(sentence) - {"training"})
        if self.phases - settings(sentence):
            return False
        if device := _HARDWARE_ASK.search(self.text):
            return _device_matches(device, sentence, self.names, self.phases)
        if "哪些模型" in self.text and len(re.findall(r"\b\w*[A-Z]\w+", sentence)) < 3:
            return False
        if not any(r.search(sentence) for r in self.relations):
            return False
        if "分贝" in self.text:
            if not _DB.search(sentence):
                return False
        elif "多少" in self.text and not _VALUE.search(sentence):
            return False
        common = self.keywords.intersection(concepts(_words(sentence)))
        if len(self.names) >= 2:
            return True
        if self.names:
            return len(common) >= 2 or "分贝" in self.text
        return len(common) >= 3 or ("分贝" in self.text and len(common) >= 2)


def _identifiers(names: set[str], *, device: bool = False) -> tuple[re.Pattern, ...]:
    return tuple(re.compile(r"(?<![\w-])" + re.escape(n)
                            + (r"s?" if device and n in {"gpu", "cpu"} else "") + r"(?![\w-])", re.I)
                 for n in sorted(names))


@memoize_render_computation
def answer_slots(query: str) -> tuple[AnswerSlot, ...]:
    if (len(query) > 1600 or query.count("？") != 3 or not query.strip().endswith("？")
            or re.search(r'["“”「」『』`]|依次|顺序|先问|优先|上一个|前者|后者|上述|该模型|它|原文|引用编号|参考文献', query)
            or numbered_labels(query)):
        return ()
    parts = question_parts(query)
    slots = []
    clauses = [q.strip() for q in query.strip().split("？")[:-1]]
    for text in sorted(clauses):
        # A repeated fragment cannot safely supply a subject to two questions.
        group = [p for p in parts if p.text in text and sum(p.text in c for c in clauses) == 1]
        if not group or not re.search(r"[\u4e00-\u9fff]", text):
            return ()
        # When the primary request is a reason, require a causal explanation.
        ask = _QUESTION.search(text)
        relations = (_REASON,) if ask and ask["why"] else tuple(b for a, b in _RULES if a.search(text))
        if not relations and not ("优化器" in text and "学习率" in text):
            continue
        names = {n for p in group for n in p.names}
        # An ellipsis can inherit a subject. A sentence about another named
        # model cannot win the slot just because it states a concrete value.
        inherited = set(group[0].context) if not names else set()
        other = {n for p in parts for n in p.names} - inherited if inherited else set()
        patterns = _identifiers(names, device=bool(_HARDWARE_ASK.search(text)))
        conflicts = _identifiers(other)
        words = frozenset(w for p in group for w in p.keywords if w.isascii())
        phases = frozenset(t for p in group for t in p.conditions)
        if patterns or len(words) >= 2:
            anchor = max(group, key=lambda p: (len(p.names), len(p.keywords)))
            slots.append(AnswerSlot(text, anchor, patterns, conflicts, words, phases, relations))
    return tuple(slots)


def reserve_answer(
    query: str, rows: list[dict], ranked: list[int], top_k: int, values: list[list[float]],
    protected: set[int],
) -> dict[int, PageSpan]:
    """Exchange at most one spare candidate for an unrepresented, unambiguous answer."""
    slots = answer_slots(query)
    if not slots or top_k < 4 or len(ranked) <= top_k:
        return {}
    primary = ranked[:top_k]
    if any(fixed_selection(rows[i]) or "_page_span" in rows[i] for i in primary):
        return {}
    protected = protected | {primary[0]}
    for j in range(len(values[primary[0]])):
        protected.add(max(primary, key=lambda i: values[i][j]))
    # Keep the strongest method claim even when it entered via ordinary BM25.
    methods = method_targets(query)
    options: list[dict[str, tuple[int, str]]] = [{} for _ in slots]
    for i in ranked[:48]:
        hit = rows[i]
        if (not single_page(hit.get("meta") or {}) or fixed_selection(hit)
                or "_page_span" in hit or float(hit.get("score") or 0) <= 0):
            continue
        for raw in SENTENCE_SPLIT.split(ranking_body(hit, query)):
            s = raw.strip()
            if i in primary and any(t.score(s) for t in methods):
                protected.add(i)
            for slot, candidates in zip(slots, options):
                if slot.matches(s):
                    candidates.setdefault(s, (i, s))
                    if i in primary:
                        protected.add(i)
    spare = [i for i in reversed(primary[1:]) if i not in protected]
    unique = [next(iter(c.values())) for c in options if len(c) == 1]
    if not spare or not (missing := [(i, s) for i, s in unique if i not in primary]):
        return {}
    new, sentence = min(missing, key=lambda row: ranked.index(row[0]))
    start = rows[new]["text"].find(sentence)
    if start < 0:
        return {}
    old = min(spare, key=lambda i: max(values[i], default=0))
    a, b = ranked.index(old), ranked.index(new)
    ranked[a], ranked[b] = new, old
    return {new: PageSpan(start, start + len(sentence))}
