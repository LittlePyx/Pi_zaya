from __future__ import annotations

import re

from kb.metric_table_order import table_order_covers


def named_metrics_covered(claim: str, evidence: str) -> bool:
    # Quantitative claims retain the established value/metric checks and their
    # precise mismatch diagnostics. This veto covers unnamed-value summaries.
    plain = re.sub(r'\[\d{1,5}\](?:\([^\n)]*\))?', '', claim)
    if re.search(r'(?<![A-Za-z0-9])\d+(?:\.\d+)?(?![A-Za-z0-9])', plain):
        return True
    return all(not re.search(rf'\b{metric}\b', claim, re.I) or re.search(rf'\b{metric}\b', evidence, re.I) for metric in ('PSNR', 'SSIM', 'LPIPS'))


def qualitative_outperformance_covered(claim: str, evidence: str) -> bool:
    """A baseline list does not itself assert an experimental improvement."""
    moderation = r'(?:performance|性能)[^.;。；\n]{0,25}(?:drops?\s+in\s+moderation|适度下降|下降幅度.{0,5}(?:温和|较小))|(?:适度|温和)[^。；\n]{0,10}(?:性能下降|下降)'
    if re.search(moderation, claim, re.I) and not re.search(moderation, evidence, re.I):
        return False
    impairment = r'accuracy[^.;。；\n]{0,55}(?:slightly\s+)?impaired\s+(?:compared\s+to|relative\s+to)\s+(?:a\s+)?normal\s+network|准确率[^。；\n]{0,35}(?:受损|降低)'
    if re.search(impairment,claim,re.I) and not re.search(impairment,evidence,re.I):
        return False
    requested = list(re.finditer(r'outperform\w*|优于|胜过', claim, re.I))
    if not requested:
        return True

    def positive(text: str, match: re.Match) -> bool:
        prefix = re.split(r'[.;。\n]|\b(?:but|whereas)\b', text[:match.end()], flags=re.I)[-1][-96:]
        prefix = re.sub(r'\bnot\s+only\b', '', prefix, flags=re.I)
        return not re.search(r'\b(?:not|never|cannot|unable)\b|不|未|无法|不能', prefix, re.I)

    supplied = list(re.finditer(r'outperform\w*|(?:our\s+(?:method|approach)|this\s+method|we)[^.;\n]{0,80}(?:better\s+than|superior\s+to)|优于|胜过', evidence, re.I))
    return all(
        any(positive(claim, wanted) == positive(evidence, actual) for actual in supplied)
        or table_order_covers(claim, evidence, wanted, positive=positive(claim, wanted))
        for wanted in requested
    )
