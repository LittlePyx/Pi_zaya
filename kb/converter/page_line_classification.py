from __future__ import annotations

import re

from kb.caption_mentions import narrative_mention


def contains_prose_assignment(text: str, spans: list[dict]) -> bool:
    """Long prose on the same baseline can straddle one assigned parameter."""
    if (text.count("=") != 1 or len(re.findall(r"\b[A-Za-z]{2,}\b", text)) < 8
            or re.search(r"[∫∑∈≤≥≈\\^_{}]", text)
            or not re.search(r"=\s*[−+-]?\d+(?:\.\d+)?\s+[A-Za-z]{2,}\b", text)):
        return False
    from .pdf_numeric_spans import assigned_subscripts

    return bool(assigned_subscripts(spans, [s.get("text", "") for s in spans]))


def looks_like_mixed_math_prose_line(text: str) -> bool:
    """Identify prose sentences that contain a short inline equation.

    Treating the whole line as display math makes the equation crop discard the
    surrounding condition, especially in two-column proposition statements.
    """

    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if narrative_mention(value):
        return True
    words = re.findall(r"\b[A-Za-z]{2,}\b", value)
    if len(words) >= 5 and re.search(r"\$10\^\{[+-]?\d{1,3}\}\$", value) and "=" not in value:
        return True
    if re.search(r"\b(?:we (?:may )?choose|minimizing)\b", value, re.I):
        return True
    if re.match(r"^(?:for (?:each|every|all|any)|where|provided that)\s+", value, re.I) and len(words) >= 3:
        return True
    # Definitions often wrap after a set or domain expression. Those lines
    # remain prose even though they contain too few words for the longer
    # conditional-sentence rule below.
    if len(words) >= 4 and re.search(r"\b(?:is|are|let|suppose|does|has)\b", value, re.I):
        return True
    if len(words) >= 3 and re.search(r"\band let\b", value, re.I):
        return True
    if re.match(r"^(?:Proposition|Theorem|Lemma|Corollary|Definition)\b", value, re.I) and len(words) >= 3:
        return True
    equation_anchors = re.findall(r"=|∈|≤|≥|\\(?:sum|int|frac|sqrt)\b", value)
    return bool(
        len(words) >= 8
        and 1 <= len(equation_anchors) <= 4
        and re.search(r"[,;:]", value)
        and re.search(r"\b(?:and|where|suppose|such that|conditional|provided|when|if)\b", value, re.I)
    )
