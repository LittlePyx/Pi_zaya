from __future__ import annotations

import re

from kb.explicit_noise_relations import _positive_scoped
from kb.evidence_term_mapping import specific_method_identities


_SPATIAL = r'(?:spatial(?:ly)?[- ]+(?:correlated|structured)\s+noise|空间(?:相关|结构化)(?:噪声)?)'
_APPLICABILITY = r'(?:allow\w*|applicable|support\w*|handl\w*|work\w*\s+with|允许|适用|支持|处理|覆盖)[^.;。；\n]{0,180}' + _SPATIAL
_EXPOSURE = r'\bexposur\w*\b|曝光'
_CONVERGENCE = r'\bconverg\w*\b|收敛'
_TRAINING_SPEED = r'(?:speed\w*|accelerat\w*|fast\w*|stabl\w*)[^.;\n]{0,40}train\w*|训练[^。；\n]{0,20}(?:加速|更快|稳定)'
_TWICE = r'\btwice\b|\b2\s*(?:[x×]|times)\b|两倍|二倍|2\s*倍'


def observation_and_experiment_details_covered(claim: str, evidence: str) -> bool:
    """Veto unstated observation/experiment facts before plan-authority fallback."""
    claim = re.sub(r'\bi\.\s*i\.\s*d\.', 'iid', claim, flags=re.I)
    evidence = re.sub(r'\bi\.\s*i\.\s*d\.', 'iid', evidence, flags=re.I)
    for comparison in re.finditer(r'comparisons?\s+(?:against|with|to)\s+([^.;\n]+)',claim,re.I):
        positive = re.split(r',?\s*not\s+(?:against|with|to)\b',comparison[1],maxsplit=1,flags=re.I)[0]
        if not specific_method_identities(positive) <= specific_method_identities(evidence):
            return False
    spatial = any(_positive_scoped(claim, m) for m in re.finditer(_APPLICABILITY + '|' + _SPATIAL + r'[^.;。；\n]{0,30}(?:适用性|applicability)', claim, re.I))
    if spatial and not any(_positive_scoped(evidence, m) for m in re.finditer(_APPLICABILITY, evidence, re.I)):
        return False
    pixel_contrast = (re.search(r'像素独立|pixel[- ]wise\s+independen\w*', claim, re.I)
                      and re.search(r'不同|代价|换成|换取|\bunlike\b|\btrade[- ]?off\b', claim, re.I))
    if pixel_contrast and not re.search(r'像素独立|pixel[- ]wise\s+independen\w*|' + _SPATIAL, evidence, re.I):
        return False
    if re.search(_EXPOSURE, claim, re.I) and not re.search(_EXPOSURE, evidence, re.I):
        return False
    input_mean = r'(?:损坏|带噪|受损)(?:输入|观测)[^。；\n]{0,45}期望[^。；\n]{0,45}干净目标|expectation\s+of\s+(?:the\s+)?corrupted\s+input[^.;\n]{0,60}clean\s+target'
    if re.search(input_mean, claim, re.I) and not re.search(input_mean, evidence, re.I):
        return False
    if re.search(_CONVERGENCE, claim, re.I):
        if not re.search(_CONVERGENCE + '|' + _TRAINING_SPEED, evidence, re.I):
            return False
        if re.search(_TWICE, claim, re.I) and not re.search(_TWICE, evidence, re.I):
            return False
    limited = r'(?:very\s+)?limited\s+number\s+of\s+training\s+pairs|训练对[^。；\n]{0,20}(?:数量|数目)[^。；\n]{0,10}有限'
    if re.search(limited, claim, re.I) and not re.search(limited, evidence, re.I):
        return False
    invariant = r'expectation[- ]matching\s+invariance|(?:期望匹配|匹配期望)[^。；\n]{0,35}(?:不变|最优)'
    if re.search(invariant, claim, re.I) and not re.search(r'same\s+conditional\s+expected\s+values|estimate\s+remains\s+unchanged|相同的?条件期望', evidence, re.I):
        return False
    observations = r'(?:two|both)\s+(?:independent\s+)?noisy\s+images|两幅独立噪声图像|两次独立噪声观测|两张[^。；\n]{0,25}噪声独立的图像'
    if any(_positive_scoped(claim, m) for m in re.finditer(observations, claim, re.I)):
        supplied = (r'independent\s+pairs\s+of\s+noisy\s+images|observe\s+each\s+source\s+image\s+twice|'
                    r'two\s+images[^.;\n]{0,100}independent\s+noises|两幅独立噪声图像|两次独立噪声观测')
        if not re.search(supplied, evidence, re.I):
            return False
    static = r'(?:quasi[- )]*)?static|(?:准)?静态'
    if re.search(static, claim, re.I) and not re.search(static, evidence, re.I):
        return False
    single = r'(?:一|单)张(?:带噪|噪声)?图像|\bsingle\s+(?:noisy[- ]?)?image\b'
    missing = r'(?:缺少|缺乏|没有)[^。；\n]{0,100}(?:准)?静态|\blacks?[^.;\n]{0,100}\bstatic\b'
    if re.search(single, claim, re.I) and any(_positive_scoped(claim, m) for m in re.finditer(missing, claim, re.I)):
        if not re.search(r'non[- ]static|not\s+(?:quasi[- ]?)?static|dynamic\s+scenes?|非(?:准)?静态', evidence, re.I):
            return False
    return True
