from __future__ import annotations

import re


_REQUIREMENTS = (
    r'statistical\s+model\s+of\s+(?:the\s+)?noise\s+distribution|噪声分布(?:的)?统计模型',
    r'(?:single|one)\s+noisy\s+(?:reali[sz]ation|measurements?)|(?:单个|一个|一次|单次)(?:的)?(?:含噪|带噪|噪声)(?:实现|观测)|(?:一份|单次)(?:含噪|带噪)观测',
    r'fixed(?:,?\s+known)?\s+noise\s+(?:model|distribution)|noise\s+(?:model|distribution)\s+is\s+fixed|固定(?:且已知)?的?噪声(?:模型|分布)|噪声(?:模型|分布)(?:是|为)?固定',
)


def noise_model_prerequisites_covered(claim: str, evidence: str) -> bool:
    """Augmenting inputs or listing noise types does not state data/model needs."""
    return all(not re.search(pattern, claim, re.I) or re.search(pattern, evidence, re.I)
               for pattern in _REQUIREMENTS)


def objective_term_covered(claim: str, evidence: str) -> bool:
    """A variable definition alone does not locate a term inside an objective."""
    loss=lambda text:bool(re.search(r'\bL\s*2\b',re.sub(r'[$_{}]',' ',text),re.I))
    if loss(claim) and re.search(r'期望|\bexpectation\b',claim,re.I) and re.search(r'不变|\bunchanged\b',claim,re.I):
        if not loss(evidence) or not re.search(r'\bestimate\s+(?:is|remains?)\s+unchanged\b|\bparameters\b[^.;\n]{0,80}\bremain\s+unchanged\b',evidence,re.I):
            return False
    if re.search(r'期望(?:损失)?(?:的)?等价|(?:expected\s+loss|expectation)\s+equivalen',claim,re.I):
        if not re.search(r'\bexpectation\b[^.;。；\n]{0,160}\b(?:is|are)\s+(?:the\s+)?(?:same\s+as|equal\s+to|equivalent\s+to)\b',evidence,re.I):
            return False
    if not re.search(r'constant\s+term|常数项', claim, re.I) or not re.search(r'loss|objective|损失|目标函数', claim, re.I):
        return True
    return bool(re.search(r'loss|objective|损失|目标函数|\\(?:sum|min)\b', evidence, re.I))
