from __future__ import annotations

import re


def _quotes_clipped_independence(claim: str, evidence: str) -> bool:
    """Retain an explicitly elided quotation, without supplying its subject."""
    flat = lambda text: re.sub(r'[^a-z0-9]', '', text.casefold())
    for literal in re.findall(r'["“]((?:…|\.{3})independent[^"”]+)["”]', claim, re.I):
        fragment = re.sub(r'^(?:…|\.{3})indepen', '', literal, flags=re.I)
        if flat(fragment) in flat(evidence):
            return True
    return False


def mislabeled_noisy_target(claim: str) -> bool:
    """Recognize the asserted target role, not a doubly noisy input or refutation."""
    for match in re.finditer(r'\bdoubly[- ]noisy\s+(?:training\s+)?target\b', claim, re.I):
        prefix=claim[max(0,match.start()-45):match.start()]
        if not re.search(r'\b(?:not|never)\s+(?:(?:a|the)\s+)?$|\bfalse\s+claim\s*[:：]?\s*$',prefix,re.I):
            return True
    return False


def explicit_premises_covered(claim: str, evidence: str) -> bool:
    """Require the displayed relation, rather than a neighboring premise."""
    from kb.explicit_noise_relations import IID_PATTERN, iid_relation_covered
    from kb.imaging_equation_binding import has_masked_frame_sum

    labeled_iid = bool(re.search(IID_PATTERN, claim, re.I) and iid_relation_covered(claim, evidence))
    if re.search(r'(?:额外|另外|另行)(?:采样|生成)[^。；\n]{0,35}噪声',claim):
        if not labeled_iid and not re.search(r'(?:draw|sampl\w*)[^.;\n]{0,70}(?:synthetic\s+noise|noise\s+sample)|(?:采样|生成)[^。；\n]{0,25}噪声',evidence,re.I):
            return False
    if re.search(r'叠加[^。；\n]{0,25}(?:合成)?噪声',claim):
        additive_measurement = (has_masked_frame_sum(evidence) or has_masked_frame_sum('$$' + evidence + '$$')) and re.search(r'\+\s*Z\b', evidence) and re.search(r'\bZ\s+is\s+(?:measurement\s+)?noise\b', evidence, re.I)
        if not additive_measurement and not re.search(r'(?:add\w*|augment\w*)[^.;\n]{0,80}noise|Z\s*[≜=:]+\s*Y\s*\+\s*M|create\s+a\s+noisier\s+version|叠加[^。；\n]{0,25}噪声',evidence,re.I):
            return False
    unbiased=r'\bunbiased(?:ness)?\b|无偏'
    if re.search(unbiased,claim,re.I) and not re.search(unbiased,evidence,re.I):
        return False
    conditional=r'conditional\s+independence|independent[^.;\n]{0,100}(?:complement|given|conditional)|条件独立'
    if re.search(conditional,claim,re.I) and not re.search(r'independen\w*[^.;\n]{0,140}(?:given|conditional)|(?:给定|条件)[^。；\n]{0,50}独立',evidence,re.I) and not _quotes_clipped_independence(claim,evidence):
        return False
    same_distribution=r'same\s+distribution|同一分布|相同分布'
    if re.search(same_distribution,claim,re.I) and re.search(r'independen\w*|独立',claim,re.I):
        if not (re.search(same_distribution+r'|i\.\s*i\.\s*d\.',evidence,re.I)
                and re.search(r'independen\w*|i\.\s*i\.\s*d\.|独立',evidence,re.I)):
            return False
    content=r'内容相同|相同[^。；\n]{0,8}内容|same\s+content'
    if re.search(content,claim,re.I) and re.search(r'独立|independen',claim,re.I):
        if not (re.search(content+r'|same\s+signal|observe\s+each\s+source\s+image\s+twice',evidence,re.I)
                and re.search(r'independen|独立',evidence,re.I)):
            return False
    if re.search(r'这三项[^。；\n]{0,35}任务|这三类[^。；\n]{0,20}任务',claim):
        if not re.search(r'three[^.;\n]{0,60}tasks|三[^。；\n]{0,30}任务',evidence,re.I):
            return False
    if re.search(r'\bno\s+source\s+in\s+(?:these(?:\s+two)?|both|the\s+two)\s+papers\b',claim,re.I):
        return False
    if mislabeled_noisy_target(claim) and not re.search(r'doubly[- ]noisy\s+(?:training\s+)?target',evidence,re.I):
        return False
    return True
