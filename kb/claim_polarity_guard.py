from __future__ import annotations

import re
from functools import lru_cache
from dataclasses import dataclass


_WORD = re.compile(r"[a-z]+(?:-[a-z]+)?", re.I)
_BREAK = re.compile(r"[,;，。！？\n]|(?<!\d)[.!?](?!\d)|\b(?:while|whereas|but)\b", re.I)
_STOP = {"a", "an", "the", "all", "any", "only", "out", "of", "on", "in", "by", "for", "to", "is", "are", "was", "were", "and", "or", "that", "it", "its", "our"}
_ACTIONS = {
    "memory": (r"stor(?:e|es|ed|ing)|retain(?:s|ed|ing)?|remember(?:s|ed|ing)?|keep(?:s|ing)?", r"discard(?:s|ed|ing)?|delet(?:e|es|ed|ing)|forget(?:s|ting)?|drop(?:s|ped|ping)?"),
    "training": (r"train(?:s|ed|ing)?|fine-tun(?:e|es|ed|ing)", r"freez(?:e|es|ing)|frozen|fix(?:es|ed|ing)?"),
    "filter": (r"filter(?:s|ed|ing)?", r""),
    "direction": (r"increas(?:e|es|ed|ing)|improv(?:e|es|ed|ing)|rais(?:e|es|ed|ing)|higher", r"decreas(?:e|es|ed|ing)|reduc(?:e|es|ed|ing)|lower"),
    "required_estimation": (r"estimat(?:e|es|ed|ing)", r""),
    "permission": (r"allow(?:s|ed|ing)?|permit(?:s|ted|ting)?", r"disallow(?:s|ed|ing)?|forbid(?:s|den|ding)?"),
    "requirement": (r"require(?:s|d)?|need(?:s|ed)?", r""),
}
_ACTION_VERB = re.compile("|".join(pattern for pair in _ACTIONS.values() for pattern in pair if pattern))
_ZH_ALIASES = (
    ("空间相关噪声", "spatially correlated noise"), ("噪声分布", "noise distribution"),
    ("允许", "allows"), ("要求", "requires"), ("能够", "ability"), ("采样", "sample"),
    ("视觉编码器", "vision encoder"), ("语言模型", "language model"),
    ("无关信息", "irrelevant information"), ("相关信息", "relevant information"),
    ("重建精度", "reconstruction accuracy"), ("重建质量", "reconstruction quality"),
    ("先前", "previous"), ("之前", "previous"), ("历史", "previous"),
    ("提示", "prompts"), ("预测", "predictions"),
    ("不能", "cannot"), ("无法", "cannot"), ("没有", "not"), ("未", "not"), ("不", "not"),
    ("存储", "stores"), ("保留", "retains"), ("记住", "remembers"), ("丢弃", "discards"),
    ("训练", "trains"), ("冻结", "freezes"), ("过滤", "filters"),
    ("提高", "increases"), ("降低", "decreases"), ("与", "and"),
)


def _action_surface(text: str) -> str:
    value = text.lower()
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
def _facts(text: str) -> tuple[_ActionFact, ...]:
    facts: list[_ActionFact] = []
    for clause in _BREAK.split(_action_surface(text)):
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


def claim_polarity_conflicts(claim: str, evidence: str) -> bool:
    """Veto aligned explicit opposites; never use absence as proof of negation.

    This is a conservative lexical constraint, not an entailment classifier.
    Numbers, units and source identity retain their existing dedicated checks.
    """
    clean_claim = re.sub(r"\[\d+\](?:\([^)]*\))?", " ", str(claim or ""))
    claim_facts, evidence_facts = _facts(clean_claim), _facts(str(evidence or ""))
    for fact in claim_facts:
        aligned = [other for other in evidence_facts if other.kind == fact.kind and len(other.object_terms & fact.object_terms) >= 2]
        if aligned and all(other.positive != fact.positive for other in aligned):
            return True
    return False


def has_checkable_action_fact(claim: str) -> bool:
    return bool(_facts(str(claim or "")))


# Compare explicit use/omission only. "Does not require" still permits use.
_USE = re.compile(
    r"(?P<no>\bwithout\b|\b(?:not|never|cannot)\s+(?:use|perform|apply|include)\b"
    r"|(?:并不|不|没有|未)(?:采用|使用|包含|进行|经过|对.{1,12}?做|做|通过)?)"
    r"|(?P<yes>\b(?:us(?:e|es|ed|ing)|via|through|perform(?:s|ed|ing)?|appl(?:y|ies|ied|ying))\b"
    r"|采用|使用|进行|经过|通过|利用|包含)", re.I,
)
_OPERATIONS = (
    ("微调", "fine tuning"), ("归一化", "normalization"), ("正则化", "regularization"),
    ("预训练", "pre training"), ("标定", "calibration"), ("校准", "calibration"),
    ("压缩", "compression"), ("采样", "sampling"), ("数据增强", "data augmentation"),
)


def _operations(text: str) -> list[tuple[bool, set[str]]]:
    from kb.evidence_term_mapping import evidence_alignment_tokens

    facts = []
    for clause in re.split(r"[;,.!?，。；！？\n]|(?:并且|且|但是|同时|而)|\b(?:but|while|whereas|and)\b", text, flags=re.I):
        for match in _USE.finditer(clause):
            obj = clause[match.end():].strip()
            if not obj or re.match(r"(?:only\b|仅|是|需要|要求|必|用|能|同|依赖|存在)", obj, re.I):
                continue
            if re.search(r"(?:不需要|无需|不必|not required to|need not|not only)\s*$", clause[:match.start()], re.I):
                continue
            surface = re.split(r"(?:\b(?:to|for|with|in|from|by)\b|来|用于|以便)", obj, maxsplit=1, flags=re.I)[0]
            surface = " ".join(surface.split()[:6])[:64]
            for zh, english in _OPERATIONS:
                surface = surface.replace(zh, f" {english} ")
            terms = {t for t in evidence_alignment_tokens(surface) if len(t) > 2}
            if len(terms) >= 2:
                facts.append((bool(match["no"]), terms))
    return facts


def explicit_operation_conflict(claim: str, evidence: str) -> bool:
    """Cross-language use vs omission of the same operation, not general entailment."""
    if not re.search(r"\b(?:without|never|not|cannot)\b|没有|未|不", claim + "\n" + evidence, re.I):
        return False
    actions = _operations(claim)
    if not actions:
        return False
    evidence_actions = _operations(evidence)
    for omitted, terms in actions:
        matches = [negative for negative, tokens in evidence_actions if len(terms & tokens) >= 2]
        if matches and all(negative != omitted for negative in matches):
            return True
    return False
