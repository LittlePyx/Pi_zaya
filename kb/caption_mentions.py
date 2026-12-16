"""Narrow distinction between a numbered subject in prose and a caption label."""
from __future__ import annotations

import re


_REFERENCE_SENTENCE = re.compile(
    r"^\s*\*{0,2}\s*(?i:table|fig(?:ure)?\.?)\s*(?:\d+|[IVXLC]+)\*{0,2}\s+"
    r"(?:compares|complements|demonstrates|depicts|highlights|illustrates|lists|"
    r"presents|provides|reports|shows|summari[sz]es)\s+\S"
)


_REFERENCE_CLAUSE = re.compile(
    r"^\s*\*{0,2}\s*(?i:fig(?:ure)?\.?)\s*\d+[A-Za-z]?\*{0,2}[,;]\s+"
    r"(?:[a-z]{3,}ing|where|which|when|while|we|the|note)\s+[a-zA-Z]"
)


def narrative_mention(text: str) -> bool:
    """A direct verb or lower-case clause following a figure reference."""
    return bool(_REFERENCE_SENTENCE.match(text) or _REFERENCE_CLAUSE.match(text))
