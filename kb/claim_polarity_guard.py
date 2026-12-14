from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from kb.claim_subject import subject_compatible

_WORD = re.compile(r"[a-z]+(?:-[a-z]+)?", re.I)
_BREAK = re.compile(r"[,;，。！？\n]|(?<!\d)[.!?](?!\d)|\b(?:while|whereas|but)\b", re.I)
_STOP = {"a", "an", "the", "all", "any", "only", "out", "of", "on", "in", "by", "for", "to", "is", "are", "was", "were", "and", "or", "that", "it", "its", "our"}
_ACTIONS = {
    "memory": (r"stor(?:e|es|ed|ing)|retain(?:s|ed|ing)?|remember(?:s|ed|ing)?|keep(?:s|ing)?", r"discard(?:s|ed|ing)?|delet(?:e|es|ed|ing)|forget(?:s|ting)?|drop(?:s|ped|ping)?"),
    "training": (r"train(?:s|ed|ing)?|fine-tun(?:e|es|ed|ing)", r"freez(?:e|es|ing)|frozen|fix(?:es|ed|ing)?"),
    "filter": (r"filter(?:s|ed|ing)?", r""),
    "direction": (r"increas(?:e|es|ed|ing)|improv(?:e|es|ed|ing)|rais(?:e|es|ed|ing)|enhanc(?:e|es|ed|ing)|higher|faster", r"decreas(?:e|es|ed|ing)|reduc(?:e|es|ed|ing)|degrad(?:e|es|ed|ing)|lower|slower"),
    "required_estimation": (r"estimat(?:e|es|ed|ing)", r""),
    "permission": (r"allow(?:s|ed|ing)?|permit(?:s|ted|ting)?|enabl(?:e|es|ed|ing)", r"disallow(?:s|ed|ing)?|forbid(?:s|den|ding)?|prevent(?:s|ed|ing)?"),
    "requirement": (r"require(?:s|d)?|need(?:s|ed)?|rely|relies|relied", r""),
}
_ACTION_VERB = re.compile("|".join(pattern for pair in _ACTIONS.values() for pattern in pair if pattern))
_ZH_ALIASES = (
    ("空间相关噪声", "spatially correlated noise"), ("噪声分布", "noise distribution"),
    ("允许", "allows"), ("要求", "requires"), ("需要", "requires"), ("依赖", "requires"), ("能够", "ability"), ("采样", "sample"),
    ("视觉编码器", "vision encoder"), ("语言模型", "language model"),
    ("无关信息", "irrelevant information"), ("相关信息", "relevant information"),
    ("重建精度", "reconstruction accuracy"), ("重建质量", "reconstruction quality"),
    ("相机位姿", "camera pose"), ("位姿初始化", "pose initialization"), ("额外标定", "additional calibration"),
    ("主动相移", "active phase shift"), ("相移", "phase shift"), ("背景噪声", "background noise"),
    ("暗计数率", "dark count rate"), ("暗计数", "dark count"), ("时间抖动", "timing jitter"),
    ("成对真值", "paired ground truth"), ("配对真值", "paired ground truth"),
    ("探测效率", "detection efficiency"), ("空间分辨率", "spatial resolution"), ("时间分辨率", "temporal resolution"),
    ("采集速度", "acquisition speed"), ("帧率", "frame rate"), ("信噪比", "signal noise ratio"),
    ("相机", "camera"), ("探测器", "detector"), ("传感器", "sensor"), ("系统", "system"), ("算法", "algorithm"), ("模型", "model"),
    ("先前", "previous"), ("之前", "previous"), ("历史", "previous"),
    ("提示", "prompts"), ("预测", "predictions"),
    ("不能", "cannot"), ("无法", "cannot"), ("没有", "not"), ("未", "not"), ("不", "not"),
    ("存储", "stores"), ("保留", "retains"), ("记住", "remembers"), ("丢弃", "discards"),
    ("训练", "trains"), ("冻结", "freezes"), ("过滤", "filters"),
    ("提高", "increases"), ("提升", "increases"), ("增强", "increases"), ("降低", "decreases"), ("减少", "decreases"), ("与", "and"),
)
_INLINE_ACRONYM_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9 -]{4,60}?)\s*\(([A-Z][A-Z0-9-]{1,10})\)")


def _extract_dynamic_pairs(evidence: str, db_dir: Path | str | None = None) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in _INLINE_ACRONYM_RE.finditer(str(evidence or "")):
        full_phrase = " ".join(m.group(1).strip().lower().split())
        acr = m.group(2).strip().lower()
        if len(full_phrase.split()) >= 2 and (acr, full_phrase) not in seen:
            seen.add((acr, full_phrase))
            pairs.append((acr, full_phrase))
    if db_dir:
        try:
            from kb.retrieval_terms import load_term_groups

            for group in load_term_groups(db_dir):
                en_targets = [t.lower() for t in group if t.isascii() and len(t.split()) >= 2]
                if not en_targets:
                    en_targets = [t.lower() for t in group if t.isascii()]
                if not en_targets:
                    continue
                canonical = en_targets[0]
                for term in group:
                    low = term.lower()
                    if low != canonical and (low, canonical) not in seen:
                        seen.add((low, canonical))
                        pairs.append((low, canonical))
        except Exception:
            pass
    return tuple(pairs[:64])


def _action_surface(text: str, extra_pairs: tuple[tuple[str, str], ...] = ()) -> str:
    value = text.lower()
    for source, target in extra_pairs:
        if source.isascii() and source.isalnum():
            value = re.sub(rf"(?<![a-z0-9]){re.escape(source)}(?![a-z0-9])", lambda _: f" {target} ", value)
        else:
            value = value.replace(source, f" {target} ")
    for source, target in _ZH_ALIASES:
        value = value.replace(source, f" {target} ")
    return re.sub(
        r"(vision encoder|language model)\s*(?:被|保持)\s*(freezes|trains)",
        lambda match: f"{match[1]} is {'frozen' if match[2] == 'freezes' else 'trained'}",
        value,
    )


@dataclass(frozen=True)
class _ActionFact:
    kind: str
    positive: bool
    object_terms: frozenset[str]


def _terms(words: list[str]) -> frozenset[str]:
    return frozenset(word[:-1] if word.endswith("s") and not word.endswith("ss") else word for word in words if word not in _STOP and len(word) >= 3)


@lru_cache(maxsize=512)
def _facts(text: str, extra_pairs: tuple[tuple[str, str], ...] = ()) -> tuple[_ActionFact, ...]:
    facts: list[_ActionFact] = []
    for clause in _BREAK.split(_action_surface(text, extra_pairs)):
        words = _WORD.findall(clause)
        for index, word in enumerate(words):
            if not _ACTION_VERB.fullmatch(word):
                continue
            for kind, (positive, negative) in _ACTIONS.items():
                polarity = True if re.fullmatch(positive, word) else False if negative and re.fullmatch(negative, word) else None
                if polarity is None:
                    continue
                prefix = words[max(0, index - 3):index]
                if kind == "required_estimation" and not set(prefix) & {"without", "require", "requires", "required", "need", "needs", "must"}:
                    continue  # Optional estimation is not contradicted by denoising without it.
                # "not only" is additive, not a negation of this action.
                negated = any(token in {"not", "cannot", "never", "without"} for token in prefix) and prefix[-2:] != ["not", "only"]
                if negated:
                    polarity = not polarity
                copulas = {"is", "are", "was", "were", "be", "been"}
                offset = 1 if prefix and prefix[-1] in copulas else 2 if len(prefix) >= 2 and prefix[-1] == "not" and prefix[-2] in copulas else 0
                object_words = words[max(0, index - offset - 4):index - offset] if offset else words[index + 1:index + 6]
                # Do not borrow the next verb's object in "discard X and retain Y".
                # Preserve coordinated nouns in "store prompts and predictions".
                if not offset:
                    for pos, token in enumerate(object_words[:-1]):
                        if token in {"and", "or"} and _ACTION_VERB.fullmatch(object_words[pos + 1]):
                            object_words = object_words[:pos]
                            break
                terms = _terms(object_words)
                if len(terms) >= 2:
                    facts.append(_ActionFact(kind, polarity, terms))
    return tuple(facts)


def claim_polarity_conflicts(claim: str, evidence: str, *, db_dir: Path | str | None = None) -> bool:
    """Veto aligned explicit opposites; never use absence as proof of negation.

    This is a conservative lexical constraint, not an entailment classifier.
    Numbers, units and source identity retain their existing dedicated checks.
    """
    clean_claim = re.sub(r"\[\d+\](?:\([^)]*\))?", " ", str(claim or ""))
    dyn_pairs = _extract_dynamic_pairs(evidence, db_dir)
    claim_facts = _facts(clean_claim, dyn_pairs)
    if not claim_facts:
        return False
    evidence_facts = [fact for part in re.split(r"(?<=[.!?。！？])\s*|\n|\b(?:while|whereas|but)\b", str(evidence or ""))
                      if subject_compatible(clean_claim, part) for fact in _facts(part, dyn_pairs)]
    for fact in claim_facts:
        aligned = [other for other in evidence_facts if other.kind == fact.kind and len(other.object_terms & fact.object_terms) >= 2]
        if aligned and all(other.positive != fact.positive for other in aligned):
            return True
    return False


def has_checkable_action_fact(claim: str) -> bool:
    return bool(_facts(str(claim or "")))


# Compare explicit use/omission only. "Does not require" still permits use.
_USE = re.compile(
    r"(?P<no>\bwithout\b|\b(?:not|never|cannot)\s+(?:use|perform|apply|include|rely\s+on)\b"
    r"|(?:并不|不|没有|未)(?:采用|使用|包含|进行|经过|依赖|对.{1,12}?做|做|通过)?)"
    r"|(?P<yes>\b(?:us(?:e|es|ed|ing)|via|through|perform(?:s|ed|ing)?|appl(?:y|ies|ied|ying)|rel(?:y|ies|ied)\s+on)\b"
    r"|采用|使用|进行|经过|通过|利用|包含|依赖)", re.I,
)
_OPERATIONS = (
    ("监督微调", "supervised fine tuning"), ("微调", "fine tuning"), ("归一化", "normalization"), ("正则化", "regularization"),
    ("预训练", "pre training"), ("额外标定", "additional calibration"), ("相机标定", "camera calibration"),
    ("标定", "calibration"), ("校准", "calibration"), ("位姿初始化", "pose initialization"),
    ("主动相移", "active phase shift"), ("相移", "phase shift"), ("去噪", "denoising"),
    ("压缩", "compression"), ("采样", "sampling"), ("数据增强", "data augmentation"),
    ("成对真值", "paired ground truth"), ("配对真值", "paired ground truth"),
)


def _operations(text: str, extra_pairs: tuple[tuple[str, str], ...] = ()) -> list[tuple[bool, set[str]]]:
    from kb.evidence_term_mapping import evidence_alignment_tokens

    facts = []
    for clause in re.split(r"[;,.!?，。；！？\n]|(?:并且|且|但是|同时|而)|\b(?:but|while|whereas|and)\b", text, flags=re.I):
        for match in _USE.finditer(clause):
            obj = clause[match.end():].strip()
            if not obj or re.match(r"(?:only\b|仅|是|需要|要求|必|用|能|同|存在)", obj, re.I):
                continue
            if re.search(r"(?:不需要|无需|不必|not required to|need not|not only)\s*$", clause[:match.start()], re.I):
                continue
            surface = re.split(r"(?:\b(?:to|for|with|in|from|by)\b|来|用于|以便)", obj, maxsplit=1, flags=re.I)[0]
            surface = " ".join(surface.split()[:6])[:64]
            for src_term, dst_term in extra_pairs:
                surface = surface.lower().replace(src_term, f" {dst_term} ")
            for zh, english in _OPERATIONS:
                surface = surface.replace(zh, f" {english} ")
            terms = {"shift" if t == "shifting" else t for t in evidence_alignment_tokens(surface) if len(t) > 2}
            if len(terms) >= 2:
                facts.append((bool(match["no"]), terms))
    return facts


def explicit_operation_conflict(claim: str, evidence: str, *, db_dir: Path | str | None = None) -> bool:
    """Cross-language use vs omission of the same operation, not general entailment."""
    if not re.search(r"\b(?:without|never|not|cannot)\b|没有|未|不", claim + "\n" + evidence, re.I):
        return False
    dyn_pairs = _extract_dynamic_pairs(evidence, db_dir)
    actions = _operations(claim, dyn_pairs)
    if not actions:
        return False
    evidence_actions = [action for part in re.split(r"(?<=[.!?。！？])\s*|\n|\b(?:while|whereas|but)\b", evidence)
                        if subject_compatible(claim, part) for action in _operations(part, dyn_pairs)]
    for omitted, terms in actions:
        matches = [negative for negative, tokens in evidence_actions if terms == tokens]
        if matches and all(negative != omitted for negative in matches):
            return True
    return False


def premise_stance(claim: str, sentence: str, *, db_dir: Path | str | None = None) -> bool | None:
    """True supports, False contradicts, None means a comparison would be unsafe."""
    if not subject_compatible(claim, sentence, strict=True):
        return None
    pairs = _extract_dynamic_pairs(sentence, db_dir)
    results: set[bool] = set()
    for left in _facts(claim, pairs):
        for right in _facts(sentence, pairs):
            if left.kind == right.kind and left.object_terms == right.object_terms:
                results.add(left.positive == right.positive)
    for omitted, terms in _operations(claim, pairs):
        for other_omitted, other_terms in _operations(sentence, pairs):
            if terms == other_terms:
                results.add(omitted == other_omitted)
    # Mixed support can never justify rewriting a response.
    return True if True in results else False if results else None


_LOADED_PREMISE_HEAD = re.compile(
    r"^(?:(?P<wh>why\b|how\s+come\b|since\b|given\s+that\b|为什么|为何|既然|难道不是)|"
    r".*(?:是不是(?:已经)?证明了|是否证明了))",
    re.I,
)


def extract_presupposed_claim(prompt: str) -> str:
    """Turn a loaded-premise question into its presupposed declarative statement."""
    raw = " ".join(str(prompt or "").split()).strip()
    if not raw or not _LOADED_PREMISE_HEAD.match(raw):
        return ""
    stmt = re.sub(r"^(?:why\s+(?:does|do|did)\s+|why\s+|how\s+come\s+|since\s+|given\s+that\s+|为什么|为何|既然|难道不是)", "", raw, flags=re.I)
    stmt = re.sub(r"^(is|are|was|were)\s+((?:the\s+|this\s+)?[\w-]+)\s+", r"\2 \1 ", stmt, flags=re.I)
    stmt = re.sub(r"(?:是不是(?:已经)?证明了|是否证明了)", "", stmt)
    return stmt.strip(" ?？。！!.,，")


def build_false_premise_guard_block(user_query: str, hits: list[dict], *, db_dir: Path | str | None = None) -> str:
    """Build a RAG prompt guard block when retrieved passages directly contradict a loaded question premise."""
    from kb.evidence_precision import premise_contradiction

    conflict = premise_contradiction(user_query, hits, db_dir=db_dir)
    if not conflict:
        return ""
    index, quote = conflict
    prefer_zh = sum(1 for c in user_query if "\u4e00" <= c <= "\u9fff") >= 2
    ref_lines = f"- [{index}] {quote}"
    if prefer_zh:
        return (
            "[前提核查提示]\n"
            "用户提问中包含的前提与以下检索原文存在直接极性/操作相反：\n"
            f"{ref_lines}\n"
            "若该原文无其他限定条件推翻，请在回答首句直接引用对应角标澄清该前提与原文不符，并准确说明原文的实际做法或结论。"
        )
    return (
        "[PREMISE CONFLICT CHECK]\n"
        "The user's question presupposes a claim that directly conflicts with retrieved evidence:\n"
        f"{ref_lines}\n"
        "Clarify this premise conflict in your opening sentence with the exact citation marker and state what the source actually reports."
    )
