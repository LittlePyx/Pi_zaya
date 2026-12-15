"""Narrow distinction between a numbered subject in prose and a caption label."""
from __future__ import annotations

import re


_REFERENCE_SENTENCE = re.compile(
    r"^\s*\*{0,2}\s*(?i:table|fig(?:ure)?\.?)\s*(?:\d+|[IVXLC]+)\*{0,2}\s+"
    r"(?:compares|complements|demonstrates|depicts|highlights|illustrates|lists|"
    r"presents|provides|reports|shows|summari[sz]es)\s+\S"
)


def narrative_mention(text: str) -> bool:
    """Only a direct, lower-case verb with no caption punctuation after the number."""
    return bool(_REFERENCE_SENTENCE.match(text))
