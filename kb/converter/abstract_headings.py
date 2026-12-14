"""Keep abstract recovery on the opening page and out of table and figure captions."""
from __future__ import annotations

import re

from .post_heading_rules import _is_caption_heading_text

_PAGE = re.compile(r"^[ \t]*<!--[ \t]*kb_page:[ \t]*(\d+)[ \t]*-->[ \t]*\r?$", re.I | re.M)


def starts_after_first_page(text: str) -> bool:
    marker = _PAGE.search(text)
    return bool(marker and marker[1].lstrip("0") != "1")


def _looks_like_abstract_candidate_line(text: str) -> bool:
    st = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(st) < 140:
        return False
    if _is_caption_heading_text(st.lstrip("*_")):
        return False
    if st.startswith(("![", "|", "<!--")) or re.match(r"^#{1,6}\s+", st):
        return False
    low = st.lower()
    if any(
        needle in low
        for needle in [
            "contents lists available",
            "article info",
            "keywords:",
            "ocis codes",
            "doi:",
            "copyright",
            "creative commons",
            "published by",
            "received:",
            "accepted:",
        ]
    ):
        return False
    words = re.findall(r"[A-Za-z]{3,}", st)
    if len(words) < 22:
        return False
    signal_hits = len(
        re.findall(
            r"\b(?:we|this|our|paper|study|work|approach|method|results?|demonstrate|"
            r"propose|show|capable|promise|however)\b",
            low,
        )
    )
    return signal_hits >= 1 or len(words) >= 35


def insert_abstract_heading_only(md: str) -> tuple[str, bool]:
    text = str(md or "")
    if starts_after_first_page(text) or re.search(r"(?mi)^#{1,6}\s+Abstract\s*$", text):
        return text, False
    lines = text.splitlines()
    out: list[str] = []
    changed = False
    spaced_re = re.compile(r"^(?:#*\s*)?A\s*B\s*S\s*T\s*R\s*A\s*C\s*T\s*$", re.IGNORECASE)
    inline_re = re.compile(r"^\s*(?:\*{1,2})?\s*Abstract\b\s*(?:\*{1,2})?\s*:?\s*(.*)$", re.IGNORECASE)

    for idx, line in enumerate(lines):
        st = (line or "").strip()
        if starts_after_first_page(st):
            out.extend(lines[idx:])
            break
        if spaced_re.match(st):
            out.append("## Abstract")
            changed = True
            continue
        m_inline = inline_re.match(st)
        if m_inline and not re.match(r"^#{1,6}\s+", st):
            tail = (m_inline.group(1) or "").strip()
            out.append("## Abstract")
            if tail:
                out.extend(["", tail])
            changed = True
            continue
        out.append(line)
    if changed:
        return "\n".join(out), True

    first_section_idx = len(lines)
    section_re = re.compile(
        r"^#{1,6}\s+(?:"
        r"\d+(?:\.\d+)*\.?\s+\S+|[IVXLC]+\.\s+\S+|"
        r"(?:introduction|background|related\s+work|results?|method(?:s|ology)?|discussion|"
        r"conclusions?|references|bibliography|structure\b|article\b))",
        re.IGNORECASE,
    )
    for idx, line in enumerate(lines):
        if section_re.match(line.strip()) or starts_after_first_page(line):
            first_section_idx = idx
            break

    candidate_idx = -1
    for idx in range(0, first_section_idx):
        if _looks_like_abstract_candidate_line((lines[idx] or "").strip()):
            candidate_idx = idx
            break
    if candidate_idx < 0:
        return text, False

    insert = ["## Abstract", ""]
    if candidate_idx > 0 and (lines[candidate_idx - 1] or "").strip():
        insert.insert(0, "")
    fixed_lines = list(lines)
    fixed_lines[candidate_idx:candidate_idx] = insert
    return "\n".join(fixed_lines), True
