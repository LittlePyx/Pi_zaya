from __future__ import annotations

import re
from typing import Optional

from .abstract_headings import starts_after_first_page
from .post_heading_rules import (
    _enforce_heading_policy,
    _is_caption_heading_text,
    _is_common_section_heading,
    _is_journal_metadata_heading,
    _parse_appendix_heading_level,
    _parse_numbered_heading_level,
)
from .post_math_rules import (
    _cleanup_stray_latex_in_text,
    _normalize_math_for_typora,
    _numeric_superscript_is_exponent_context,
    _numeric_superscript_to_unicode,
    _restore_inline_math_connector_boundaries,
    fix_math_markdown,
    normalize_adjacent_inline_math_superscripts,
    restore_bare_tagged_display_math,
)
from .page_math_boundaries import (
    normalize_display_math_delimiter_lines,
    repair_page_display_math_boundaries,
    transform_markdown_pages,
)
from .post_references import (
    _format_references,
    _is_post_references_resume_heading_line,
    _is_references_heading_line,
    can_relocate_early_references,
)
from .post_layout_repairs import (
    _extract_box_sidebars,
    _repair_dangling_heading_continuations,
)
from .prose_fidelity import repair_prose_fidelity
from .tables import normalize_markdown_tables_document
from .heuristics import _looks_like_author_name_line
from .text_utils import _looks_like_body_figure_reference_sentence, _normalize_text, normalize_pdf_characters, unmark_figure_reference





def _cleanup_noise_lines(md: str) -> str:
    lines = md.splitlines()
    out = []
    # Simple deduplication of blank lines and noise
    for ln in lines:
        if not ln.strip():
            if out and not out[-1].strip():
                continue
            out.append(ln)
            continue
        out.append(ln)
    return "\n".join(out)


def _drop_ocr_placeholder_lines(md: str) -> str:
    if not md:
        return md
    pat = re.compile(
        r"\((?:incomplete\s+visible|partially\s+visible|not\s+fully\s+visible)\)|\b(?:unreadable|illegible)\b",
        flags=re.IGNORECASE,
    )
    lines = md.splitlines()
    out: list[str] = []
    in_fence = False
    in_math = False
    for ln in lines:
        st = ln.strip()
        if re.match(r"^\s*```", ln):
            in_fence = not in_fence
            out.append(ln)
            continue
        if st == "$$":
            in_math = not in_math
            out.append(ln)
            continue
        if (not in_fence) and (not in_math) and pat.search(st):
            continue
        out.append(ln)
    return "\n".join(out)

def _fix_malformed_code_fences(md: str) -> str:
    """
    Recover from OCR/VL malformed fenced code blocks, e.g.:
      ```
      10010001
      10101100 ```
    where the closing fence is not on a standalone line and causes the rest
    of the document to render as a giant code block in Markdown viewers.
    """
    lines = md.splitlines()
    out: list[str] = []
    in_fence = False

    open_re = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*$")
    close_only_re = re.compile(r"^\s*```\s*$")
    close_tail_re = re.compile(r"^(.*\S)\s+```\s*$")
    heading_re = re.compile(r"^\s*#{1,6}\s+\S")
    image_re = re.compile(r"^\s*!\[[^\]]*\]\([^)]+\)\s*$")

    for ln in lines:
        st = ln.strip()

        if not in_fence:
            if open_re.match(st):
                out.append(st)
                in_fence = True
                continue
            # Stray trailing fences outside code blocks: drop only the fence tail.
            m_tail = close_tail_re.match(ln)
            if m_tail:
                out.append((m_tail.group(1) or "").rstrip())
                continue
            out.append(ln)
            continue

        # Inside fence:
        # If structural markdown starts, the fence was likely malformed/open too long.
        if heading_re.match(st) or image_re.match(st):
            out.append("```")
            in_fence = False
            out.append(ln)
            continue

        if close_only_re.match(st):
            out.append("```")
            in_fence = False
            continue

        # Handle inline closing fence at end of content line.
        m_close_tail = close_tail_re.match(ln)
        if m_close_tail:
            out.append((m_close_tail.group(1) or "").rstrip())
            out.append("```")
            in_fence = False
            continue

        out.append(ln)

    # Ensure fenced block balance.
    if in_fence:
        out.append("```")

    return "\n".join(out)

def _convert_caption_following_tabular_lines(md: str) -> str:
    # Logic to attach captions to tables if they got separated
    # This is a bit complex in regex, maybe simplified version here
    return md


def _normalize_markdown_tables(md: str) -> str:
    return normalize_markdown_tables_document(md)


def _drop_standalone_journal_metadata_lines(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    for line in lines:
        line = re.sub(
            r"\s+#\d{3,10}\s*-\s*\$\d+(?:\.\d+)?\s+USD\b.*$",
            "",
            str(line or ""),
            flags=re.IGNORECASE,
        ).rstrip()
        st = line.strip()
        if re.fullmatch(
            r"#\d{3,10}\s*-\s*\\?\$\d+(?:\.\d+)?\s+USD(?:\s+\(C\)\s+\d{4}\s+OSA)?",
            st,
            flags=re.IGNORECASE,
        ):
            continue
        if re.fullmatch(
            r"#{1,6}\s+\d{1,2}\s+\w+\s+\d{4}\s*/\s*Vol\.\s*\d+.*OPTICS EXPRESS\s+\d+",
            st,
            flags=re.IGNORECASE,
        ):
            continue
        if st and (_is_journal_metadata_heading(st) or _looks_like_running_journal_header_line(st)):
            continue
        out.append(line)
    return "\n".join(out)


def _looks_like_running_journal_header_line(text: str) -> bool:
    t = _normalize_text(text or "").strip()
    if not t:
        return False
    t_no_hash = re.sub(r"^#{1,6}\s+", "", t).strip()
    low = t_no_hash.lower()
    if re.fullmatch(r"nature\s*\|\s*vol\.?\s*\d+.*\|\s*\d{1,5}", low):
        return True
    if re.fullmatch(r"www\.nature\.com/(?:nature|articles|[-a-z0-9_/]+)", low):
        return True
    if re.fullmatch(
        r"(?:vol\.\s*\d+\s*,\s*no\.\s*\d+\s*/\s*[^/]{3,40}\s*/\s*(?:optics express|optica|applied optics|optics letters|biomedical optics express|journal of the optical society of america(?:\s+[ab])?)\s+\d{1,6}"
        r"|(?:\d{1,2}\s+[a-z]+\s+\d{4}|[a-z]+\s+\d{4})\s*/\s*vol\.\s*\d+[^/]{0,30}/\s*(?:optics express|optica|applied optics|optics letters|biomedical optics express)\s+\d{1,6})",
        low,
    ):
        return True
    if re.fullmatch(
        r"ieee\s+[a-z0-9&,\-\s]{3,70}\s+\[\d{1,5}\]\s+"
        r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        r"\s+(?:19|20)\d{2}",
        low,
    ):
        return True
    has_page_marker = bool(re.search(r"\bpage\s+\d+\s+of\s+\d+\b", low))
    has_journal_name = bool(
        re.search(
            r"\b(?:light:\s*science\s*&\s*applications|optics express|natural photonics|nature photonics|advanced science news)\b",
            low,
        )
    )
    has_volume_marker = bool(re.search(r"\(\d{4}\)\s+\d+[:\s]\d+", t_no_hash))
    has_author_pair = bool(re.search(r"\b[A-Z][a-z]+(?:\s+and\s+[A-Z][a-z]+)\b", t_no_hash))
    return bool(has_page_marker and (has_journal_name or has_volume_marker or has_author_pair))

def _reflow_hard_wrapped_paragraphs(md: str) -> str:
    lines = md.splitlines()
    out: list[str] = []
    buf: list[str] = []

    fence_re = re.compile(r"^\s*```")
    heading_re = re.compile(r"^\s*#{1,6}\s+")
    list_re = re.compile(r"^\s*(?:[-*+]\s+|\d+\.\s+|\[\d{1,4}\]\s+)")
    table_re = re.compile(r"^\s*\|")
    math_marker = re.compile(r"^\s*\$\$")
    caption_like_re = re.compile(r"^\s*(?:\*{1,2}\s*)?(?:fig(?:ure)?\.?|table)\s*(?:\d+[A-Za-z]?|[A-Za-z](?:\.\d+)?|[IVXLC]+)\b", re.IGNORECASE)
    italic_line_re = re.compile(r"^\s*\*[^*].*\*\s*$")

    in_fence = False
    in_math = False

    def flush_buf():
        nonlocal buf
        if not buf:
            return
        # Join with space
        merged = " ".join(buf).replace("  ", " ")
        out.append(merged)
        buf = []

    for line in lines:
        s = line.strip()
        if fence_re.match(line):
            flush_buf()
            in_fence = not in_fence
            out.append(line)
            continue
        if math_marker.match(line):
            flush_buf()
            in_math = not in_math
            out.append(line)
            continue
        
        if in_fence or in_math:
            out.append(line)
            continue
        
        if not s:
            flush_buf()
            out.append(line)
            continue
        
        if (
            heading_re.match(line)
            or list_re.match(line)
            or table_re.match(line)
            or caption_like_re.match(line)
            or italic_line_re.match(line)
            or _looks_like_promotable_numbered_heading_line(s)
            or _is_references_heading_line(s)
            or _is_post_references_resume_heading_line(s)
        ):
            flush_buf()
            out.append(line)
            continue
            
        # Standalone bare list/reference marker line (e.g. "8." or "[8]") starts a new item
        # and should join with following lines rather than trailing onto the previous paragraph.
        if re.fullmatch(r"(?:\d{1,4}\.|\[\d{1,4}\])", s):
            flush_buf()
            buf.append(s)
            continue

        # Image link
        if s.startswith("![") and s.endswith(")"):
            flush_buf()
            out.append(line)
            continue
            
        # Otherwise, regular text line, buffer it
        buf.append(s)

    flush_buf()
    return "\n".join(out)

def _split_inline_heading_markers(md: str) -> str:
    """
    Put inline heading markers onto a new line.
    Example:
      "... (20 of 21) ## ADVANCED SCIENCE NEWS ..."
      ->
      "... (20 of 21)"
      "## ADVANCED SCIENCE NEWS ..."
    """
    # Common publisher footer pattern:
    # "... (20 of 21) ADVANCED SCIENCE NEWS ..."
    # Force a line break after the page marker before all-caps titles.
    md = re.sub(
        r"(\(\s*\d+\s+of\s+\d+\s*\))\s+(?=(?:##\s+)?[A-Z][A-Z ]{5,}\b)",
        r"\1\n",
        md,
    )

    lines = md.splitlines()
    out: list[str] = []
    in_fence = False
    in_math = False

    for line in lines:
        s = line.strip()
        if re.match(r"^\s*```", line):
            in_fence = not in_fence
            out.append(line)
            continue
        if s == "$$":
            in_math = not in_math
            out.append(line)
            continue
        if in_fence or in_math or (s.startswith("|") and s.endswith("|")):
            out.append(line)
            continue

        cur = line
        # Repeatedly split if there are multiple inline headings in one line.
        while True:
            m = re.search(r"\s(#{1,6}\s+\S)", cur)
            if not m:
                break
            idx = m.start(1)
            if idx <= 0:
                break
            left = cur[:idx].rstrip()
            right = cur[idx:].lstrip()
            # Avoid splitting URL anchors like ".../path#section".
            if idx > 0 and cur[idx - 1] in "/_-":
                break
            if left:
                out.append(left)
            cur = right
            if re.match(r"^\s*#{1,6}\s+", cur):
                break
        out.append(cur)

    return "\n".join(out)


def _split_inline_structural_heading_labels(md: str) -> str:
    if not md:
        return md
    label_map = {
        "ABSTRACT": "Abstract",
        "INTRODUCTION": "INTRODUCTION",
        "BACKGROUND": "Background",
        "RELATED WORK": "Related Work",
        "METHOD": "Methods",
        "METHODS": "Methods",
        "MATERIALS AND METHODS": "Materials and Methods",
        "RESULT": "RESULTS",
        "RESULTS": "RESULTS",
        "DISCUSSION": "Discussion",
        "CONCLUSION": "Conclusion",
        "CONCLUSIONS": "Conclusions",
        "REFERENCES": "References",
    }
    label_alt = "|".join(re.escape(key) for key in sorted(label_map, key=len, reverse=True))
    label_re = re.compile(rf"^({label_alt})\s+(.{{20,}})$")
    lines = md.splitlines()
    out: list[str] = []
    in_fence = False
    in_math = False
    for line in lines:
        st = str(line or "").strip()
        if re.match(r"^\s*```", line):
            in_fence = not in_fence
            out.append(line)
            continue
        if st == "$$":
            in_math = not in_math
            out.append(line)
            continue
        if in_fence or in_math or re.match(r"^#{1,6}\s+", st):
            out.append(line)
            continue
        match = label_re.match(st)
        if not match:
            out.append(line)
            continue
        label = (match.group(1) or "").strip()
        tail = (match.group(2) or "").strip()
        if not tail or tail.startswith(("[", "(", "{", "|", "![", "$$")):
            out.append(line)
            continue
        if label in {"REFERENCES"} and not re.match(r"^\[\s*\d{1,4}\s*\]", tail):
            out.append(line)
            continue
        out.append(f"## {label_map.get(label, label.title())}")
        out.append("")
        out.append(tail)
    return "\n".join(out)


def _fix_split_numbered_headings(md: str) -> str:
    # "1\nIntroduction" -> "1 Introduction"
    # Copied from legacy converter logic roughly
    lines = md.splitlines()
    out: list[str] = []
    i = 0
    in_fence = False
    in_math = False
    while i < len(lines):
        line = lines[i]
        st = line.strip()
        if re.match(r"^\s*```", line):
            in_fence = not in_fence
            out.append(line)
            i += 1
            continue
        if st == "$$":
            in_math = not in_math
            out.append(line)
            i += 1
            continue
        if in_fence or in_math:
            out.append(line)
            i += 1
            continue

        if i + 1 < len(lines):
            next_line = lines[i+1]
            next_st = next_line.strip()
            # If line is just a small section token (number/letter), not arbitrary digits.
            is_small_number_token = bool(
                re.fullmatch(r"\d{1,2}(?:\.\d{1,2}){0,3}\.?", st)
            )
            is_letter_token = bool(re.fullmatch(r"[A-Z]\.?", st))
            next_is_heading_like = bool(
                re.match(
                    r"^(?:[A-Z][A-Za-z0-9][^\n]{0,140}|"
                    r"(?:abstract|introduction|related work|method(?:s|ology)?|"
                    r"experiment(?:s|al)?|results?|discussion|conclusion|references|appendix)\b)",
                    next_st,
                    re.IGNORECASE,
                )
            )
            next_is_structure = bool(
                re.match(r"^(?:#{1,6}\s+|```|\$\$|!\[[^\]]*\]\([^)]+\)|\|)", next_st)
            )
            if (is_small_number_token or is_letter_token):
                if next_st and next_is_heading_like and (not next_is_structure) and (not _parse_numbered_heading_level(next_st)):
                    # Merge split heading token + title line.
                    out.append(f"{st} {next_st}")
                    i += 2
                    continue
        out.append(line)
        i += 1
    return "\n".join(out)


def _repair_split_roman_section_headings(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    i = 0
    in_fence = False
    in_math = False
    page_marker_re = re.compile(r"^<!--\s*kb_page:\s*\d{1,5}\s*-->$", re.IGNORECASE)
    bare_roman_heading_re = re.compile(r"^(#{1,6})\s+([IVXLC]+)\.\s*$", re.IGNORECASE)

    def _looks_like_roman_heading_tail(text: str) -> bool:
        st = _normalize_text(text or "").strip()
        if not st or len(st) > 80:
            return False
        if re.match(r"^#{1,6}\s+", st) or st.startswith(("![", "|", "$$", "```")):
            return False
        if _is_common_section_heading(st):
            return True
        if re.fullmatch(r"[A-Z][A-Z0-9 /&,\-]{2,79}", st):
            words = re.findall(r"[A-Z]{3,}", st)
            return bool(words)
        return False

    while i < len(lines):
        line = lines[i]
        st = str(line or "").strip()
        if re.match(r"^\s*```", line):
            in_fence = not in_fence
            out.append(line)
            i += 1
            continue
        if st == "$$":
            in_math = not in_math
            out.append(line)
            i += 1
            continue
        if in_fence or in_math:
            out.append(line)
            i += 1
            continue

        match = bare_roman_heading_re.match(st)
        if not match:
            out.append(line)
            i += 1
            continue

        skipped: list[str] = []
        tail_idx = -1
        for j in range(i + 1, min(len(lines), i + 8)):
            nxt = str(lines[j] or "").strip()
            if not nxt or page_marker_re.match(nxt):
                skipped.append(lines[j])
                continue
            if _looks_like_roman_heading_tail(nxt):
                tail_idx = j
            break
        if tail_idx < 0:
            out.append(line)
            i += 1
            continue

        out.append(f"{match.group(1)} {match.group(2).upper()}. {str(lines[tail_idx] or '').strip()}")
        out.extend(skipped)
        i = tail_idx + 1

    return "\n".join(out)


def _looks_like_promotable_numbered_heading_line(line: str) -> bool:
    t = _normalize_text(line or "").strip()
    if not t:
        return False
    m = re.match(r"^(\d+(?:\.\d+)*)\.?\s+(.+)$", t)
    if not m:
        return False
    head = (m.group(2) or "").strip()
    if not head:
        return False
    # OCR/VL placeholders should never be promoted to headings.
    if re.search(
        r"\((?:incomplete\s+visible|partially\s+visible|not\s+fully\s+visible)\)|\b(?:unreadable|illegible)\b",
        head,
        flags=re.IGNORECASE,
    ):
        return False
    # Avoid converting body sentences like "1. this method ...".
    if re.match(r"^[a-z]", head):
        return False
    # Reject references-like initials (e.g., "4. J. R. ...") that often appear
    # when references are partially visible on dense pages.
    if re.match(r"^(?:[A-Z]\.\s*){1,6}(?:[A-Z][A-Za-z'\-]+\.?)?(?:\s*\(|\s*,|$)", head):
        long_words = re.findall(r"[A-Za-z]{4,}", head)
        if len(long_words) <= 1:
            return False
    if len(head) > 140:
        return False
    # Plot axes are commonly extracted as one standalone line beginning with
    # several tick values (for example ``48 96 168 ... Encoder input``).  The
    # first tick otherwise looks like a section number and gets promoted.
    if re.match(r"^(?:\d+(?:\.\d+)?\s+){2,}", head):
        return False
    if head.endswith((".", "!", "?", ";", ":")):
        return False
    if (head.count(",") >= 3) or ("http" in head.lower()) or ("doi" in head.lower()) or ("@" in head):
        return False
    # Numeric table rows like "22.85 .4057 ..." are not section headings.
    numish_n = len(re.findall(r"\b\d+(?:\.\d+)?\b", head))
    word_n = len(re.findall(r"\b[A-Za-z]{2,}\b", head))
    short_alpha_n = len(re.findall(r"\b[A-Za-z]\b", head))
    if word_n == 0 and short_alpha_n >= 1:
        return False
    if any(ch in head for ch in "()[]{}") and word_n <= 1:
        return False
    if numish_n >= 3 and word_n <= 1:
        return False
    if numish_n >= 5:
        return False
    if _is_caption_heading_text(head):
        return False
    return True


def _promote_bare_numbered_headings(md: str) -> str:
    """
    Promote standalone numbered headings that VL OCR emitted without markdown markers:
      "2.1. Methods" -> "### 2.1. Methods" (title-aware section depth)
    """
    lines = md.splitlines()
    out: list[str] = []
    in_fence = False
    in_math = False
    in_refs = False
    seen_numbered_titles: set[str] = set()

    for ln in lines:
        st = ln.strip()
        if re.match(r"^\s*```", ln):
            in_fence = not in_fence
            out.append(ln)
            continue
        if st == "$$":
            in_math = not in_math
            out.append(ln)
            continue
        if _is_references_heading_line(st):
            in_refs = True
            out.append(ln)
            continue
        if in_refs and _is_post_references_resume_heading_line(st):
            in_refs = False
        if in_fence or in_math or in_refs:
            out.append(ln)
            continue
        if re.match(r"^\s*#{1,6}\s+", ln):
            existing_title = re.sub(r"^\s*#{1,6}\s+", "", st).strip()
            if _parse_numbered_heading_level(existing_title) is not None:
                seen_numbered_titles.add(_normalize_text(existing_title).strip().lower())
            out.append(ln)
            continue

        if _looks_like_promotable_numbered_heading_line(st):
            m = re.match(r"^(\d+(?:\.\d+)*)\.?\s+(.+)$", st)
            if m:
                normalized_title = _normalize_text(st).strip().lower()
                # A repeated bare copy after the real Markdown heading is a
                # running header/footer, not a second document section.
                if normalized_title in seen_numbered_titles:
                    out.append(ln)
                    continue
                nums = [x for x in (m.group(1) or "").split(".") if x]
                depth = max(1, len(nums))
                lvl = min(6, depth + 1)  # reserve H1 for document title
                out.append("#" * lvl + " " + st)
                seen_numbered_titles.add(normalized_title)
                continue

        out.append(ln)

    return "\n".join(out)

def _unwrap_math_wrapped_headings(md: str) -> str:
    """
    Fix headings that were wrapped into inline-math by OCR/LLM, e.g.:
      $1. Introduction$  ->  # 1. Introduction
      $5. Conclusion$    ->  # 5. Conclusion
    Keep it deterministic and conservative.
    """
    lines = md.splitlines()
    out: list[str] = []
    for ln in lines:
        s = ln.strip()
        m = re.match(r"^\$(.+)\$$", s)
        if not m:
            out.append(ln)
            continue
        inner = (m.group(1) or "").strip()
        if not inner:
            out.append(ln)
            continue
        # Looks like a section heading (numbered / roman / appendix / common names)
        looks = False
        if re.match(r"^\d+(?:\.\d+)*\.?\s+\S+", inner):
            looks = True
        elif re.match(r"^[IVX]+\.\s+\S+", inner, re.IGNORECASE):
            looks = True
        elif re.match(r"^[A-Z]\.\s+\S+", inner):
            looks = True
        elif _is_common_section_heading(inner):
            looks = True
        # Reject if it looks like actual math
        if looks and (len(re.findall(r"[=^_{}\\\[\]]", inner)) == 0) and re.search(r"[A-Za-z]{3,}", inner):
            lvl = _parse_numbered_heading_level(inner) or _parse_appendix_heading_level(inner) or (2 if re.match(r"^[IVX]+\.", inner, re.IGNORECASE) else 1)
            lvl = int(min(4, max(1, lvl)))
            out.append("#" * lvl + " " + inner)
        else:
            out.append(ln)
    return "\n".join(out)


def _promote_document_title_line(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    first_content_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip():
            first_content_idx = idx
            break
    if first_content_idx is None:
        return md

    first_line = lines[first_content_idx].strip()
    if re.match(r"^#{1,6}\s+", first_line):
        return md
    if first_line.startswith("![") or first_line.startswith("|") or first_line in {"$$", "```"}:
        return md
    if len(first_line) < 12 or len(first_line) > 220:
        return md
    if "@" in first_line:
        return md
    if _is_caption_heading_text(first_line):
        return md
    if _is_journal_metadata_heading(first_line):
        return md
    if re.search(r"\b(?:department|university|institute|school|laboratory|lab)\b", first_line, flags=re.IGNORECASE):
        return md
    if first_line.count(",") >= 3 or first_line.count(";") >= 2:
        return md
    if len(re.findall(r"[A-Za-z]{2,}", first_line)) < 4:
        return md

    saw_anchor_heading = False
    for line in lines[first_content_idx + 1 : first_content_idx + 16]:
        st = line.strip()
        if not st:
            continue
        if re.match(r"^#{1,6}\s+", st):
            title = re.sub(r"^#{1,6}\s+", "", st).strip()
            if _is_common_section_heading(title) or _parse_numbered_heading_level(title) is not None:
                saw_anchor_heading = True
                break
        if _looks_like_promotable_numbered_heading_line(st):
            saw_anchor_heading = True
            break
    if not saw_anchor_heading:
        return md

    lines[first_content_idx] = "# " + first_line
    return "\n".join(lines)


def _normalize_body_citation_markers(md: str) -> str:
    """
    Normalize in-body numeric citations to plain bracket markers:
      [ 188 ] -> [188]
      [190-195] -> [190-195]
      $^{[199, 200]}$ -> [199,200]

    Keep references list entries unchanged.
    """
    bare_citation_signal = bool(
        re.search(r"\bVOC\d{4}\s+\d{1,4}\b", md or "", flags=re.IGNORECASE)
        or re.search(r"\b(?:transformer\s+)?framework\s+\d{1,4}\s*,\s*\d{1,4}\b", md or "", flags=re.IGNORECASE)
        or re.search(r"\btasks?\s+\d{1,4}\s*[\u2013\u2014\-]\s*\d{1,4}\b", md or "", flags=re.IGNORECASE)
    )
    if not md or (
        not any(tok in md for tok in ("[", "<sup", "^{", "\\textsuperscript"))
        and not re.search(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]", md)
        and not bare_citation_signal
    ):
        return md

    def _norm_cite_inner(inner: str) -> str:
        inner = (inner or "").strip()
        inner = inner.replace("\u2013", "-")
        inner = inner.replace("\u2014", "-")
        inner = re.sub(r"\s*[,;]\s*", ",", inner)
        inner = re.sub(r"\s*-\s*", "-", inner)
        inner = re.sub(r"\s+", "", inner)
        return inner

    def _norm_cite(tok: str) -> str:
        t = (tok or "").strip()
        if t.startswith("[") and t.endswith("]"):
            inner = t[1:-1]
        else:
            inner = t
        inner = _norm_cite_inner(inner)
        return f"[{inner}]"

    cite_pat = re.compile(r"\[\s*\d{1,4}(?:\s*[,;\u2013\-]\s*\d{1,4})*\s*\](?!\()")
    sup_pat = re.compile(r"\$\s*\^\{\s*(\[\s*\d{1,4}(?:\s*[,;\u2013\-]\s*\d{1,4})*\s*\])\s*\}\s*\$")
    bare_sup_pat = re.compile(r"\^\{\s*(\[\s*\d{1,4}(?:\s*[,;\u2013\-]\s*\d{1,4})*\s*\])\s*\}")
    html_sup_pat = re.compile(
        r"<sup>\s*(?:\[\s*)?(\d{1,4}(?:\s*[,;\u2013\u2014\-]\s*\d{1,4})*)(?:\s*\])?\s*</sup>",
        re.IGNORECASE,
    )
    math_plain_sup_pat = re.compile(r"\$\s*\^\{\s*(\d{1,4}(?:\s*[,;\u2013\u2014\-]\s*\d{1,4})*)\s*\}\s*\$")
    bare_plain_sup_pat = re.compile(r"(?<!\w)\^\{\s*(\d{1,4}(?:\s*[,;\u2013\u2014\-]\s*\d{1,4})*)\s*\}")
    latex_textsup_pat = re.compile(
        r"\\textsuperscript\{\s*(?:\[\s*)?(\d{1,4}(?:\s*[,;\u2013\u2014\-]\s*\d{1,4})*)(?:\s*\])?\s*\}"
    )

    sup_digit_map = str.maketrans({
        "⁰": "0",
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9",
    })
    unicode_sup_pat = re.compile(r"([⁰¹²³⁴⁵⁶⁷⁸⁹]{1,6})")

    lines = md.splitlines()
    out: list[str] = []
    in_refs = False
    in_fence = False
    in_math = False

    for ln in lines:
        st = ln.strip()
        if re.match(r"^\s*```", ln):
            in_fence = not in_fence
            out.append(ln)
            continue
        if st == "$$":
            in_math = not in_math
            out.append(ln)
            continue
        if _is_references_heading_line(st):
            in_refs = True
            out.append(ln)
            continue
        if in_refs and _is_post_references_resume_heading_line(st):
            in_refs = False

        if in_refs or in_fence or in_math:
            out.append(ln)
            continue
        # Guardrail: references-like lines can appear even when heading detection misses.
        # Do not re-wrap these into superscript form again.
        try:
            leading_ref_like = bool(
                re.match(r"^\s*(?:\[\s*\d{1,4}\s*\]|\$\s*\^\{\s*\[\s*\d{1,4}\s*\]\s*\}\s*\$)", st)
            )
            if leading_ref_like:
                many_markers = len(re.findall(r"\[\s*\d{1,4}\s*\]", st)) >= 3
                has_year = bool(re.search(r"\b(?:19|20)\d{2}\b", st))
                if many_markers or has_year:
                    out.append(ln)
                    continue
        except Exception:
            pass
        if re.match(r"^#{1,6}\s+", st) or re.match(r"^\s*!\[[^\]]*\]\([^)]+\)", st) or st.startswith("|"):
            out.append(ln)
            continue

        placeholders: dict[str, str] = {}

        def _stash(value: str) -> str:
            key = f"__CITEBR_{len(placeholders)}__"
            placeholders[key] = value
            return key

        def _sup_repl(m: re.Match) -> str:
            return _stash(_norm_cite(m.group(1) or ""))

        def _wrapped_numeric_sup_repl(m: re.Match) -> str:
            body = m.group(1) or ""
            if "[" not in m.group(0) and _numeric_superscript_is_exponent_context(
                t,
                m.start(),
                body,
            ):
                return _stash(_numeric_superscript_to_unicode(body))
            return _stash(_norm_cite(body))

        def _plain_sup_repl(m: re.Match) -> str:
            # A detached sign followed by a numeric superscript can be
            # one printed exponent. Never promote its magnitude to a cite.
            if re.search(r"\^\{\s*[−+-]\s*\}\s*$", t[max(0, m.start()-32):m.start()]):
                return m.group(0)
            return _stash(_norm_cite(m.group(1) or ""))

        def _unicode_sup_repl(m: re.Match) -> str:
            # Both signs of a power and trailing ionic charges belong
            # to the notation, even when the base is an unfamiliar word.
            before = t[m.start() - 1] if m.start() else None
            after = t[m.end()] if m.end() < len(t) else None
            if before in {"⁺", "⁻", "ℓ"} or after in {"⁺", "⁻"}:
                return m.group(0)
            body = (m.group(1) or "").translate(sup_digit_map)
            if _numeric_superscript_is_exponent_context(t, m.start(), body):
                return m.group(0)
            return _stash(_norm_cite(body))

        opaque: dict[str, str] = {}

        def _protect(match: re.Match) -> str:
            fragment = match[0]
            if sup_pat.fullmatch(fragment) or math_plain_sup_pat.fullmatch(fragment):
                return fragment
            key = f"__CITEMATH_{len(opaque)}__"
            while key in ln:
                key = "_" + key
            opaque[key] = fragment
            return key

        # A superscript inside a complete formula may follow ")" or "}".
        # Keep interval endpoints, powers, and literal code out of citation cleanup.
        t = re.sub(r"(`+)[^`\n]*?\1|(?<![\\$])\$(?!\$)(?:\\.|[^$\\\n])+\$(?!\$)", _protect, ln)
        # Normalize escaped citation brackets from OCR/PDF text layer: \[12-14\] -> [12-14]
        t = re.sub(r"\\\[\s*(\d{1,4}(?:\s*[,;\u2013\-]\s*\d{1,4})*)\s*\\\]", r"[\1]", t)
        t = sup_pat.sub(_sup_repl, t)
        t = bare_sup_pat.sub(_sup_repl, t)
        t = html_sup_pat.sub(_wrapped_numeric_sup_repl, t)
        t = math_plain_sup_pat.sub(_plain_sup_repl, t)
        t = bare_plain_sup_pat.sub(_plain_sup_repl, t)
        t = latex_textsup_pat.sub(_wrapped_numeric_sup_repl, t)
        t = cite_pat.sub(lambda m: _norm_cite(m.group(0) or ""), t)
        t = unicode_sup_pat.sub(_unicode_sup_repl, t)
        # Some VL outputs drop the bracket/superscript wrapper entirely and leave
        # citation numbers inline, e.g. "VOC2007 31 and VOC2012 32 datasets" or
        # "transformer framework 33 , 34". Keep this intentionally narrow so we
        # do not rewrite ordinary prose numbers.
        t = re.sub(
            r"\b(VOC\d{4})\s+(\d{1,4})(?=\s+(?:and\b|datasets?\b|images?\b|data\b))",
            lambda m: f"{m.group(1)} {_stash(_norm_cite(m.group(2) or ''))}",
            t,
            flags=re.IGNORECASE,
        )
        t = re.sub(
            r"\b((?:transformer\s+)?framework)\s+(\d{1,4})\s*,\s*(\d{1,4})(?=\s+[A-Za-z])",
            lambda m: f"{m.group(1)} {_stash(_norm_cite(f'{m.group(2)},{m.group(3)}'))}",
            t,
            flags=re.IGNORECASE,
        )
        t = re.sub(
            r"\b(tasks?)\s+(\d{1,4})\s*[\u2013\u2014\-]\s*(\d{1,4})(?=\s*(?:[.,;:]\s*)?[A-Za-z])",
            lambda m: f"{m.group(1)} {_stash(_norm_cite(f'{m.group(2)}-{m.group(3)}'))}",
            t,
            flags=re.IGNORECASE,
        )

        for k, v in placeholders.items():
            t = t.replace(k, v)
        t = re.sub(
            r"(?<=[A-Za-z0-9\)\*])(\[(?:\d{1,4}(?:[,\-]\d{1,4})*)\])",
            r" \1",
            t,
        )
        for key, value in opaque.items():
            t = t.replace(key, value)
        out.append(t)

    return "\n".join(out)


def _body_joiner(md: str):
    compounds = None

    def join(left: str, right: str) -> str:
        nonlocal compounds
        left, right = left.rstrip(), right.lstrip()
        if not left.endswith("-") or re.match(r"(?:and|or|nor)\b", right):
            return (left + " " + right).strip()
        # A second, unbroken occurrence establishes the hyphen. Only
        # scan the document when there is a candidate split to check.
        if compounds is None:
            compounds = set(re.findall(r"\b[A-Za-z]+-[A-Za-z]+\b", md))
        prefix = re.search(r"\b[A-Za-z]+-$", left[-100:])
        suffix = re.match(r"[A-Za-z]+\b", right)
        if prefix and suffix and prefix[0] + suffix[0] in compounds:
            return left + right
        return left[:-1] + right

    return join


def _merge_obvious_body_continuation_lines(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    in_refs = False
    in_fence = False
    in_math = False
    image_re = re.compile(r"^\s*!\[[^\]]*\]\([^)]+\)\s*$")
    caption_re = re.compile(r"^\s*\*\*(?:Figure|Table)\s+[A-Za-z0-9]+\.\*\*")
    heading_re = re.compile(r"^\s*#{1,6}\s+")
    table_re = re.compile(r"^\s*\|")
    ref_entry_re = re.compile(r"^\s*\[\s*\d{1,4}\s*\]\s+")
    page_marker_re = re.compile(r"^\s*<!--\s*kb_page:\s*\d+\s*-->\s*$", re.IGNORECASE)

    def _is_body_line(s: str) -> bool:
        st = (s or "").strip()
        if not st:
            return False
        if (
            image_re.match(st)
            or caption_re.match(st)
            or heading_re.match(st)
            or table_re.match(st)
            or page_marker_re.match(st)
        ):
            return False
        if re.match(r"^\*[^*].*\*$", st):
            return False
        if ref_entry_re.match(st) or re.match(r"^\d{1,3}\s+[A-Z][a-z]{2,}\b", st):
            return False
        if re.match(r"^\s*```", st) or st == "$$":
            return False
        if _looks_like_formulaish_heading_text(st):
            return False
        return True

    def _looks_incomplete_prefix(s: str, *, known_body: bool = False) -> bool:
        raw = (s or "").rstrip()
        if not known_body and not _is_body_line(raw):
            return False
        # Only the tail controls every continuation rule below.  Once the loop
        # has established that ``merged`` consists solely of body lines,
        # repeatedly normalizing and reclassifying the growing paragraph makes
        # the pass quadratic on long papers without changing its decision.
        st = _normalize_text(raw[-512:]).strip()
        if st.endswith("-"):
            return True
        if st.endswith((".", "!", "?", ":", ";")):
            return False
        return bool(
            re.search(
                r"\b(?:the|a|an|this|that|these|those|of|with|for|from|to|in|on|by|as|despite|due|because|same|see)\s*$",
                st,
                flags=re.IGNORECASE,
            )
        )

    def _looks_continuation(s: str) -> bool:
        st = _normalize_text(s or "").strip()
        if not _is_body_line(st):
            return False
        return bool(
            re.match(r'^[a-z(\"\']', st)
            or re.match(r"^(?:absence|square|which|that|while|where|with|and|or|for|to|in|on|by)\b", st)
            or re.match(r"^(?:voc\d{4}|pascal)\b", st, flags=re.IGNORECASE)
        )

    _join_lines = _body_joiner(md)

    i = 0
    while i < len(lines):
        ln = lines[i]
        st = ln.strip()
        if re.match(r"^\s*```", ln):
            in_fence = not in_fence
            out.append(ln)
            i += 1
            continue
        if st == "$$":
            in_math = not in_math
            out.append(ln)
            i += 1
            continue
        if _is_references_heading_line(st):
            in_refs = True
            out.append(ln)
            i += 1
            continue
        if in_refs and _is_post_references_resume_heading_line(st):
            in_refs = False
        if in_refs or in_fence or in_math or not _is_body_line(ln):
            out.append(ln)
            i += 1
            continue

        merged = ln
        j = i + 1
        while True:
            blank_count = 0
            k = j
            while k < len(lines) and not (lines[k] or "").strip():
                blank_count += 1
                k += 1
            if blank_count > 1 or k >= len(lines) or not _is_body_line(lines[k]):
                break
            if not (
                _looks_incomplete_prefix(merged, known_body=True)
                or _looks_continuation(lines[k])
            ):
                break
            merged = _join_lines(merged, lines[k])
            j = k + 1
        out.append(merged)
        i = j

    return "\n".join(out)


def _repair_sentence_split_by_figure_blocks(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    image_re = re.compile(r"^\s*!\[[^\]]*\]\([^)]+\)\s*$")
    caption_re = re.compile(r"^\s*\*\*(?:Figure|Table)\s+[A-Za-z0-9]+\.\*\*")
    heading_re = re.compile(r"^\s*#{1,6}\s+")
    table_re = re.compile(r"^\s*\|")
    page_marker_re = re.compile(r"^\s*<!--\s*kb_page:\s*\d+\s*-->\s*$", re.IGNORECASE)

    def _is_body_line(s: str) -> bool:
        st = (s or "").strip()
        if not st:
            return False
        if (
            image_re.match(st)
            or caption_re.match(st)
            or heading_re.match(st)
            or table_re.match(st)
            or page_marker_re.match(st)
        ):
            return False
        if re.match(r"^\*[^*].*\*$", st):
            return False
        if re.match(r"^\s*```", st) or st == "$$":
            return False
        return True

    def _looks_incomplete_prefix(s: str) -> bool:
        st = _normalize_text(s or "").strip()
        if not _is_body_line(st):
            return False
        if st.endswith((".", "!", "?", ":", ";")):
            return False
        if st.endswith("-"):
            return True
        return bool(re.search(r"\b(?:the|a|an|this|that|these|those|of|with|for|from|to|in|on|by|as|despite|due|because)\s*$", st, flags=re.IGNORECASE))

    def _looks_continuation(s: str) -> bool:
        st = _normalize_text(s or "").strip()
        if not _is_body_line(st):
            return False
        return bool(
            re.match(r'^[a-z(\"\']', st)
            or re.match(r"^(?:absence|square|which|that|while|where|with|and|or|for|to|in|on|by)\b", st)
            or re.match(r"^(?:voc\d{4}|pascal)\b", st, flags=re.IGNORECASE)
        )

    _join_lines = _body_joiner(md)

    i = 0
    while i < len(lines):
        st = (lines[i] or "").strip()
        if not image_re.match(st):
            out.append(lines[i])
            i += 1
            continue

        block: list[str] = [lines[i]]
        j = i + 1
        while j < len(lines):
            s = (lines[j] or "").strip()
            if (not s) or caption_re.match(s):
                block.append(lines[j])
                j += 1
                continue
            break

        next_idx = j
        while next_idx < len(lines) and not (lines[next_idx] or "").strip():
            next_idx += 1
        if (not out) or next_idx >= len(lines) or (not _looks_continuation(lines[next_idx])):
            out.extend(block)
            i = j
            continue

        prev_idx = len(out) - 1
        while prev_idx >= 0 and not (out[prev_idx] or "").strip():
            prev_idx -= 1
        if prev_idx < 0 or not _looks_incomplete_prefix(out[prev_idx]):
            out.extend(block)
            i = j
            continue

        para_lines: list[str] = []
        k = next_idx
        while k < len(lines):
            s = (lines[k] or "").strip()
            if not s:
                break
            if not _is_body_line(s):
                break
            para_lines.append(lines[k])
            k += 1
        if not para_lines:
            out.extend(block)
            i = j
            continue

        out[prev_idx] = _join_lines(out[prev_idx], para_lines[0])
        out.extend(para_lines[1:])
        if out and out[-1].strip():
            out.append("")
        out.extend(block)
        i = k
        continue

    return "\n".join(out)


def _looks_like_numbered_formula_fragment(text: str) -> bool:
    t = _normalize_text(text or "").strip()
    match = re.match(r"^\d+(?:\.\d+)*\.?\s+(.+)$", t)
    if match:
        tail = str(match.group(1) or "").strip()
        # Vision extraction can promote a display-equation row such as
        # ``1 L K P L K d −`` to H2 before the surrounding math is normalized.
        # Real section titles contain ordinary words; formula shards instead
        # have a dense run of one-letter variables and operators. Keep this
        # narrow so ``3 L2-Regularized Reconstruction`` stays structural.
        single_letter_tokens = re.findall(r"(?<![A-Za-z])[A-Za-z](?![A-Za-z])", tail)
        ordinary_words = re.findall(r"\b[A-Za-z]{3,}\b", tail)
        operator_signal = bool(
            re.search(r"[=<>~+*/−±≡∑∏{}]|\\(?:ln|log|exp|sum|prod)\b", tail)
        )
        math_symbol_signal = bool(
            operator_signal
            or re.search(r"[πσ∀∃⌊⌋̃]", tail)
            or re.search(r"[\x00-\x1f\ufffd]", tail)
        )
        leading_fragment_signal = bool(
            re.match(r"^(?:[.,=<>~+*/−±≡]|[πσ∀∃⌊⌋̃]|[\x00-\x1f\ufffd])", tail)
        )
        if math_symbol_signal and (not ordinary_words or leading_fragment_signal):
            return True
        if operator_signal and len(single_letter_tokens) >= 3 and len(ordinary_words) <= 1:
            return True
        if math_symbol_signal and len(single_letter_tokens) >= 3 and "⌋" in tail:
            return True
        if re.search(r"[§‡]", tail) and len(ordinary_words) >= 8:
            return True
    return bool(
        re.match(
            r"^\d+(?:\.\d+)*\.?\s+(?:∥|‖|\|\||\\parallel\b|\$)",
            t,
            flags=re.IGNORECASE,
        )
    )


def _looks_like_formulaish_heading_text(text: str) -> bool:
    raw = (text or "").strip()
    # This classifier only decides whether a short line could be a heading.
    # Vision conversion can emit an entire multi-sentence paragraph on one
    # line; running heading regexes (especially repeated-number full matches)
    # over those lines can backtrack for minutes during finalization.
    if len(raw) > 512:
        return False
    t = _normalize_text(raw).strip()
    if not t:
        return False
    # Plot axes and tick labels sometimes arrive as Markdown headings. They
    # are never useful document structure and render as giant numeric rows.
    if re.fullmatch(r"(?:\d+(?:\.\d+)?\s*){2,}", t):
        return True
    mathish = bool(re.search(r"[=^_{}\\|<>~∑⊛⊙∘¼½¾×÷±·⋅]", t))
    controlish = bool(re.search(r"[\x00-\x1f\ufffd]", t))
    if _is_common_section_heading(t):
        return False
    numbered_formula_fragment = _looks_like_numbered_formula_fragment(t)
    if _parse_numbered_heading_level(t) is not None and not numbered_formula_fragment:
        return False
    if _is_caption_heading_text(t):
        return False
    if numbered_formula_fragment:
        return True
    if re.match(r"^(?:[A-Za-z]\s+){1,5}[A-Za-z]{1,3}\b.*\bwhich\s+follows\b", t, flags=re.IGNORECASE):
        return True
    if not (mathish or controlish):
        if _parse_appendix_heading_level(t) is not None:
            return False
        return False
    word_count = len(re.findall(r"[A-Za-z]{2,}", t))
    weird_count = sum(1 for ch in t if not (ch.isalnum() or ch.isspace() or ch in "-,:;()'./&[]"))
    return bool(word_count <= 6 or weird_count >= 3)


def _demote_formulaish_headings(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    in_fence = False
    in_math = False
    heading_re = re.compile(r"^(#{1,6})\s+(.*)$")

    def _next_non_empty(idx: int) -> str:
        for j in range(idx + 1, len(lines)):
            st = (lines[j] or "").strip()
            if st:
                return st
        return ""

    for idx, ln in enumerate(lines):
        st = ln.strip()
        if re.match(r"^\s*```", ln):
            in_fence = not in_fence
            out.append(ln)
            continue
        if st == "$$":
            in_math = not in_math
            out.append(ln)
            continue
        if in_fence or in_math:
            out.append(ln)
            continue
        m = heading_re.match(ln)
        if not m:
            out.append(ln)
            continue
        title = (m.group(2) or "").strip()
        if not _looks_like_formulaish_heading_text(title):
            out.append(ln)
            continue
        next_st = _normalize_text(_next_non_empty(idx))
        if next_st and (next_st[:1].islower() or re.match(r"^(?:with|where|and|or|for|to|in|on|by)\b", next_st, flags=re.IGNORECASE)):
            out.append(title)
            continue
        out.append(title)
    return "\n".join(out)


def _demote_questionnaire_answer_headings(md: str) -> str:
    """Restore questionnaire answers captured as long H2 headings.

    Dataset cards sometimes place a numbered question and its answer on the
    same extracted line.  A long heading containing a completed question plus
    trailing answer prose is not document structure; removing only the heading
    prefix preserves every source word and keeps chunking honest.
    """

    out: list[str] = []
    for line in str(md or "").splitlines():
        match = re.match(r"^##\s+((?:\d{1,2}\.)\s+.+)$", line.strip())
        content = str(match.group(1) or "").strip() if match else ""
        if (
            match
            and "?" in content
            and not content.endswith("?")
            and len(content.split()) > 15
        ):
            out.append(content)
        else:
            out.append(line)
    return "\n".join(out)


def _repair_common_ocr_word_splits(text: str) -> str:
    if not text:
        return ""
    out = str(text)
    
    def _with_preserved_case(match_text: str, replacement: str) -> str:
        alpha = next((ch for ch in match_text if ch.isalpha()), "")
        if match_text.isupper():
            return replacement.upper()
        if alpha and alpha.isupper():
            return replacement[:1].upper() + replacement[1:]
        return replacement

    out = re.sub(
        r"\bfl\s+at-\s*fi\s+eld(ed|ing|s)?\b",
        lambda m: _with_preserved_case(m.group(0), "flat-field" + str(m.group(1) or "")),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bflatfi\s+eld(ed|ing|s)?\b",
        lambda m: _with_preserved_case(m.group(0), "flat-field" + str(m.group(1) or "")),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bflatfield(ed|ing|s)?\b",
        lambda m: _with_preserved_case(m.group(0), "flat-field" + str(m.group(1) or "")),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bsacri\s+fi\s+c(e|es|ed|ing)\b",
        lambda m: _with_preserved_case(m.group(0), "sacrific" + str(m.group(1) or "")),
        out,
        flags=re.IGNORECASE,
    )

    out = re.sub(
        r"\bfl\s+ip\b",
        lambda m: _with_preserved_case(m.group(0), "flip"),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bfi\s+lter(s?)\b",
        lambda m: _with_preserved_case(m.group(0), "filter" + str(m.group(1) or "")),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bfi\s+ber(s?)\b",
        lambda m: _with_preserved_case(m.group(0), "fiber" + str(m.group(1) or "")),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bfi\s+eld(ed|ing|s)?\b",
        lambda m: _with_preserved_case(m.group(0), "field" + str(m.group(1) or "")),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bside-by-\s+side\b",
        lambda m: _with_preserved_case(m.group(0), "side-by-side"),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bpolysterene\b",
        lambda m: _with_preserved_case(m.group(0), "polystyrene"),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bcondensor\b",
        lambda m: _with_preserved_case(m.group(0), "condenser"),
        out,
        flags=re.IGNORECASE,
    )

    out = re.sub(
        r"\b([a-z]{2,4})\s+fi\s+([a-z]{2,})\b",
        lambda m: m.group(1) + "fi" + m.group(2),
        out,
    )
    out = re.sub(
        r"\b([a-z]{2,4})\s+fl\s+([a-z]{2,})\b",
        lambda m: m.group(1) + "fl" + m.group(2),
        out,
    )
    out = re.sub(
        r"\b([A-Za-z]{2,})-\s*fi\s+([a-z]{2,})\b",
        lambda m: m.group(1) + "-fi" + m.group(2),
        out,
    )
    out = re.sub(
        r"\b([A-Za-z]{2,})-\s*fl\s+([a-z]{2,})\b",
        lambda m: m.group(1) + "-fl" + m.group(2),
        out,
    )
    return out


def _normalize_caption_panel_ranges(text: str) -> str:
    if not text:
        return ""
    out = str(text)
    out = re.sub(
        r"\(\s*([A-Za-z])\s*(\d+)\s*[-–—?]+\s*([A-Za-z])\s*(\d+)\s*\)",
        lambda m: (
            f"({m.group(1)}{m.group(2)}-{m.group(3)}{m.group(4)})"
            if m.group(1).lower() == m.group(3).lower()
            else m.group(0)
        ),
        out,
    )
    out = re.sub(
        r"\b([a-z])\s*[-–—]\s*([a-z])(?=\s+(?:at|and|,|\.|\)|$))",
        lambda m: f"{m.group(1)}-{m.group(2)}",
        out,
    )
    return out


def _join_wrapped_words(text: str, compounds: set[str] | None = None) -> str:
    def join(match):
        left, right = match.groups()
        intact = left + "-" + right
        return intact if compounds and intact in compounds else left + right

    return re.sub(r"\b([A-Za-z]{3,})-\s+(?!(?:and|or|nor)\b)([a-z]{2,})\b", join, text)


def caption_repair_key(line: str) -> str:
    """Compare candidate additions using the same separators and word wraps as the reader text."""
    value = _join_wrapped_words(_normalize_text(line))
    # The original link can precede a plain caption inside the bibliography.
    # Compare its label with the formatted one without touching the body.
    value = re.sub(r"^Figure ([Ss]?\d{1,4}[A-Za-z]?)\s*[.:|] ", r"**Figure \1.** ", value)
    return re.sub(r"^(\*\*(?:Figure|Table|Algorithm) \w+\.\*\*) \| ", r"\1 ", value)


def _normalize_common_rendering_artifacts(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    in_fence = False
    in_display_math = False
    caption_line_re = re.compile(r"^\s*\*\*(?:Figure|Table)\s+[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)?\.\*\*", re.IGNORECASE)
    unit_letters = "mWlLsSA"
    # A separately printed spelling resolves ambiguous wraps such as
    # 'scale- independent'. Retain the previous behavior if both occur.
    compounds = set(re.findall(r"(?<![\w/-])[A-Za-z]{3,}-[a-z]{2,}(?![\w/-])", md))
    if compounds:
        fused = set(re.findall(r"(?<![\w/-])[A-Za-z]{5,}(?![\w/-])", md))
        compounds = {word for word in compounds if word.replace("-", "") not in fused}
    for ln in lines:
        if re.match(r"^\s*```", ln):
            in_fence = not in_fence
            out.append(ln)
            continue
        if in_fence:
            out.append(ln)
            continue
        if ln.strip() == "$$":
            in_display_math = not in_display_math
            out.append(ln)
            continue
        t = normalize_pdf_characters(ln)
        t = re.sub(
            rf"\\mu([{unit_letters}])\b",
            lambda m: f"\\mu\\mathrm{{{m.group(1)}}}",
            t,
        )
        t = t.replace("掳C", "°C")
        t = re.sub(
            rf"(?<!\$)\b(\d+(?:\.\d+)?)\s*[μµ]\s*([{unit_letters}])\b",
            lambda m: f"${m.group(1)}\\,\\mu\\mathrm{{{m.group(2)}}}$",
            t,
        )
        t = re.sub(
            rf"\\mu\s+(?!\\mathrm\{{)([{unit_letters}])\b",
            lambda m: f"\\mu\\mathrm{{{m.group(1)}}}",
            t,
        )
        t = re.sub(
            rf"\\mu\$(?!\\mathrm\{{)([{unit_letters}])\b",
            lambda m: f"\\mu\\mathrm{{{m.group(1)}}}$",
            t,
        )
        t = re.sub(
            rf"(?<!\$)\b(\d+(?:\.\d+)?)\s*μ\s*([{unit_letters}])\b",
            lambda m: f"${m.group(1)}\\,\\mu\\mathrm{{{m.group(2)}}}$",
            t,
        )
        t = re.sub(
            rf"(?<!\$)\b(\d+(?:\.\d+)?)\s*μm\b",
            lambda m: f"${m.group(1)}\\,\\mu\\mathrm{{m}}$",
            t,
        )
        t = re.sub(
            rf"\$(\d+(?:\.\d+)?)\s*\\,?\s*\\mu(?:\\mathrm\{{([{unit_letters}])\}})?\$\s*([{unit_letters}])\b",
            lambda m: f"${m.group(1)}\\,\\mu\\mathrm{{{m.group(2) or m.group(3)}}}$",
            t,
        )
        t = re.sub(
            rf"(?<!\$)\b(\d+(?:\.\d+)?)\s+\$\\mu(?:\\mathrm\{{([{unit_letters}])\}})?\$\s*([{unit_letters}])\b",
            lambda m: f"${m.group(1)}\\,\\mu\\mathrm{{{m.group(2) or m.group(3)}}}$",
            t,
        )
        t = re.sub(
            rf"(?<!\$)\b(\d+(?:\.\d+)?)\s+\$\\mu\\mathrm\{{([{unit_letters}])\}}\$",
            lambda m: f"${m.group(1)}\\,\\mu\\mathrm{{{m.group(2)}}}$",
            t,
        )
        t = re.sub(r"\biISM-\s+APR\b", "iISM-APR", t)
        t = _join_wrapped_words(t, compounds)
        t = _repair_common_ocr_word_splits(t)
        t = re.sub(r"\bonflat-fielded\b", "on flat-fielded", t)
        t = re.sub(r"\b(Fig\.|Figure)\s+(\d+)\s+([a-z])\b", r"\1 \2\3", t)
        t = re.sub(r"\biISM\s+[’']\s+s\b", "iISM's", t)
        t = re.sub(r"(?<=[A-Za-z])\((see\s+(?:eq|fig(?:ure)?)\b)", lambda m: " (" + m.group(1), t, flags=re.IGNORECASE)
        t = re.sub(r"\(\s*([A-Za-z])\s*(\d+)\s*[−-]\s*([A-Za-z])\s*(\d+)\s*\)", lambda m: f"({m.group(1)}{m.group(2)}–{m.group(3)}{m.group(4)})" if m.group(1).lower() == m.group(3).lower() else m.group(0), t)
        if not in_display_math and r"\mu\mathrm{" in t:
            inline_parts = re.split(r"(\$[^$\n]*\$)", t)
            for idx in range(0, len(inline_parts), 2):
                inline_parts[idx] = re.sub(
                    r"(?<![A-Za-z0-9])([-+]?\d+(?:\.\d+)?\s*(?:~|\\,)?\s*\\mu\\mathrm\{[A-Za-z]{1,8}\})",
                    lambda m: f"${m.group(1)}$",
                    inline_parts[idx],
                )
            t = "".join(inline_parts)
        out.append(t)
    return "\n".join(out)


def _normalize_figure_caption_blocks(md: str) -> str:
    """
    Normalize figure/table caption presentation:
    - Use a canonical Markdown caption form for figures/tables:
      `**Figure 3.** ...` / `**Table A.** ...`
    - If image alt contains a full caption but no visible caption line follows,
      inject one deterministic caption line after the image.
    """
    if not md:
        return md

    image_re = re.compile(r"^\s*!\[([^\]]*)\]\([^)]+\)\s*$")
    caption_re = re.compile(
        r"^\s*(?:\*{1,2}\s*)?(?:fig(?:ure)?\.?|table)\s*(?:\d+[A-Za-z]?|[A-Za-z](?:\.\d+)?|[IVXLC]+)\b",
        flags=re.IGNORECASE,
    )

    def _caption_id(text: str) -> Optional[str]:
        m = re.match(
            r"^\s*(?:\*{1,2}\s*)?(?:fig(?:ure)?\.?|table)\s*(\d+[A-Za-z]?|[A-Za-z](?:\.\d+)?|[IVXLC]+)\b",
            _normalize_text(text or "").strip(),
            flags=re.IGNORECASE,
        )
        if not m:
            return None
        return (m.group(1) or "").strip().lower()

    def _caption_from_alt(alt: str) -> Optional[str]:
        t = _normalize_text(alt or "").strip()
        if not t:
            return None
        if not caption_re.match(t):
            return None
        # Skip generic alt text like "Figure" / "Fig. 3".
        if re.fullmatch(r"(?i)(?:figure|fig\.?|table)\s*\d*[A-Za-z]?", t):
            return None
        words = re.findall(r"[A-Za-z]{2,}", t)
        if len(words) < 5:
            return None
        if len(t) < 24:
            return None
        return t

    def _format_caption_line(line: str) -> str:
        t = _normalize_text(line or "").strip()
        # Remove one layer of markdown emphasis and normalize spacing.
        t = re.sub(r"^\*{1,2}\s*", "", t)
        t = re.sub(r"\s*\*{1,2}$", "", t)
        t = re.sub(r"(?i)\b((?:fig(?:ure)?\.?|table)\s*[A-Za-z0-9]+)\.\s*\*{1,2}\s*", r"\1. ", t)
        t = re.sub(r"\.\*{1,2}\s+\*{1,2}([a-z])\*\*", r". **\1**", t, flags=re.IGNORECASE)
        t = re.sub(r"\s{2,}", " ", t).strip()
        if not t:
            return ""
        m = re.match(
            r"^(fig(?:ure)?\.?|table)\s*([A-Za-z]\.\d{1,3}(?=[.:|])|[A-Za-z0-9]+)\s*(?:[.:]\s*|\-\s*|\s+)?(.*)$",
            t,
            flags=re.IGNORECASE,
        )
        if not m:
            return t
        kind_raw = (m.group(1) or "").strip().lower()
        ident = (m.group(2) or "").strip()
        tail = (m.group(3) or "").strip()
        tail = re.sub(r"^\*{1,2}\s*", "", tail).strip()
        tail = re.sub(r"^[\|\s\.\:\-]+", "", tail).strip()
        kind = "Table" if kind_raw.startswith("table") else "Figure"
        if tail:
            return f"**{kind} {ident}.** {tail}"
        return f"**{kind} {ident}.**"

    lines = md.splitlines()
    out: list[str] = []
    in_fence = False
    in_math = False
    in_refs = False
    pending_alt_caption: Optional[str] = None
    pending_alt_id: Optional[str] = None
    pending_after_image = False
    last_image_line: Optional[str] = None

    for ln in lines:
        st = ln.strip()

        if re.match(r"^\s*```", ln):
            if pending_after_image and pending_alt_caption:
                out.append(f"*{pending_alt_caption}*")
                out.append("")
            pending_alt_caption = None
            pending_alt_id = None
            pending_after_image = False
            in_fence = not in_fence
            out.append(ln)
            continue
        if st == "$$":
            if pending_after_image and pending_alt_caption:
                out.append(f"*{pending_alt_caption}*")
                out.append("")
            pending_alt_caption = None
            pending_alt_id = None
            pending_after_image = False
            in_math = not in_math
            out.append(ln)
            continue
        if _is_references_heading_line(st):
            if pending_after_image and pending_alt_caption:
                out.append(f"*{pending_alt_caption}*")
                out.append("")
            pending_alt_caption = None
            pending_alt_id = None
            pending_after_image = False
            in_refs = True
            out.append(ln)
            continue
        if in_refs and _is_post_references_resume_heading_line(st):
            in_refs = False

        if in_fence or in_math or in_refs:
            out.append(ln)
            continue

        if pending_after_image:
            if not st:
                out.append(ln)
                continue
            if caption_re.match(st) and (not _looks_like_body_figure_reference_sentence(st)):
                cur_cap_id = _caption_id(st)
                # If the detected caption clearly belongs to another figure/table,
                # do not consume it for the previous image.
                if pending_alt_id and cur_cap_id and (cur_cap_id != pending_alt_id):
                    if pending_alt_caption:
                        out.append(f"*{pending_alt_caption}*")
                        out.append("")
                    pending_alt_caption = None
                    pending_alt_id = None
                    pending_after_image = False
                    # Continue processing current line normally below.
                else:
                    cap = _format_caption_line(ln)
                    if cap:
                        out.append(cap)
                    pending_alt_caption = None
                    pending_alt_id = None
                    pending_after_image = False
                    continue
            # No explicit caption followed image: inject from alt if we have one.
            if pending_after_image and pending_alt_caption:
                out.append(_format_caption_line(pending_alt_caption))
                out.append("")
            pending_alt_caption = None
            pending_alt_id = None
            pending_after_image = False

        m_img = image_re.match(ln)
        if m_img:
            norm_img = st
            if last_image_line and norm_img == last_image_line:
                continue
            out.append(ln)
            pending_alt_caption = _caption_from_alt(m_img.group(1) or "")
            pending_alt_id = _caption_id(m_img.group(1) or "") if pending_alt_caption else None
            pending_after_image = True
            last_image_line = norm_img
            continue

        if st:
            last_image_line = None

        if caption_re.match(st) and (not _looks_like_body_figure_reference_sentence(st)):
            cap = _format_caption_line(ln)
            if cap:
                out.append(cap)
                continue

        out.append(ln)

    if pending_after_image and pending_alt_caption:
        out.append(_format_caption_line(pending_alt_caption))

    return "\n".join(out)


def _repair_body_figure_reference_captions(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    in_fence = False
    in_math = False
    for ln in lines:
        st = ln.strip()
        if re.match(r"^\s*```", ln):
            in_fence = not in_fence
            out.append(ln)
            continue
        if st == "$$":
            in_math = not in_math
            out.append(ln)
            continue
        if in_fence or in_math:
            out.append(ln)
            continue
        if not _looks_like_body_figure_reference_sentence(st):
            out.append(ln)
            continue
        repaired = unmark_figure_reference(_normalize_text(st))
        repaired = re.sub(
            r"(?i)^(figure|fig\.?)\s*(\d+[A-Za-z])\.\s*,\s*",
            lambda m: f"Figure {m.group(2)}, ",
            repaired,
        )
        repaired = re.sub(r"(?i)^((?:figure|fig\.?)\s*\d+[a-z])\.\s*(?=[-–—]\s*[a-z]\b)", r"\1", repaired)
        repaired = re.sub(r"(?i)^fig\.\s*", "Figure ", repaired)
        out.append(repaired)
    return "\n".join(out)


def _dedupe_repeated_image_targets_within_page(md: str) -> str:
    """Keep one canonical occurrence of an identical image on a page.

    Vision output can describe panel labels and then emit the same full-figure
    asset repeatedly. Adjacent-only dedupe misses this when labels or captions
    sit between the links. Exact targets are safe to dedupe within one physical
    page; cross-page repetitions are preserved.
    """

    if not md:
        return md
    lines = md.splitlines()
    image_re = re.compile(r"^\s*!\[([^\]]*)]\(([^)]+)\)\s*$")
    page_re = re.compile(r"^\s*<!--\s*kb_page:\s*(\d+)\s*-->\s*$", re.IGNORECASE)
    caption_re = re.compile(r"^\s*\*\*(?:Figure|Table)\s+[A-Za-z0-9]+\.\*\*", re.IGNORECASE)
    panel_label_re = re.compile(
        r"^(?:data|generated|prediction|predicted|ground\s+truth|input|output|reference)$",
        re.IGNORECASE,
    )

    page_no = 1
    groups: dict[tuple[int, str], list[tuple[int, int]]] = {}
    for index, line in enumerate(lines):
        page_match = page_re.match(line)
        if page_match:
            page_no = int(page_match.group(1))
            continue
        match = image_re.match(line)
        if not match:
            continue
        alt = _normalize_text(match.group(1) or "").strip()
        target = str(match.group(2) or "").strip().strip("<>")
        score = 0
        if alt and not re.fullmatch(r"(?i)(?:figure|fig\.?|table)\s*\d*[A-Za-z]?", alt):
            score += 2
        elif re.match(r"(?i)^(?:figure|fig\.?|table)\s*\d+[A-Za-z]?\b", alt):
            score += 1
        for probe in range(index + 1, min(len(lines), index + 5)):
            candidate = lines[probe].strip()
            if not candidate:
                continue
            if caption_re.match(candidate):
                score += 3
            break
        groups.setdefault((page_no, target), []).append((index, score))

    drop: set[int] = set()
    for occurrences in groups.values():
        if len(occurrences) <= 1:
            continue
        keep_index, _ = max(occurrences, key=lambda item: (item[1], item[0]))
        for image_index, _ in occurrences:
            if image_index == keep_index:
                continue
            drop.add(image_index)
            previous = image_index - 1
            while previous >= 0 and not lines[previous].strip():
                previous -= 1
            if previous >= 0 and panel_label_re.fullmatch(lines[previous].strip()):
                drop.add(previous)

    if not drop:
        return md
    fixed = "\n".join(line for index, line in enumerate(lines) if index not in drop)
    if md.endswith("\n"):
        fixed += "\n"
    return fixed


def _dedupe_nearby_repeated_captions(md: str) -> str:
    if not md:
        return md

    lines = md.splitlines()
    caption_re = re.compile(r"^\s*\*\*(Figure|Table)\s+([A-Za-z0-9]+)\.\*\*\s*(.*)$", re.IGNORECASE)
    image_re = re.compile(r"^\s*!\[([^\]]*)\]\([^)]+\)\s*$")

    def _caption_key(line: str) -> tuple[str, str, str] | None:
        m = caption_re.match((line or "").strip())
        if not m:
            return None
        kind = (m.group(1) or "").strip().lower()
        ident = (m.group(2) or "").strip()
        tail = " ".join((m.group(3) or "").split())
        return kind, ident, tail

    def _caption_related_continuation(idx: int) -> str:
        parts: list[str] = []
        for k in range(idx + 1, min(len(lines), idx + 5)):
            st = (lines[k] or "").strip()
            if not st:
                if parts:
                    break
                continue
            if image_re.match(st) or caption_re.match(st) or re.match(r"^#{1,6}\s+", st) or st.startswith("|"):
                break
            parts.append(_normalize_text(st))
        return " ".join(parts).strip()

    def _caption_quality(idx: int) -> int:
        key = _caption_key(lines[idx])
        if key is None:
            return -10_000
        _, _, tail = key
        continuation = _caption_related_continuation(idx)
        blob = " ".join(x for x in [tail, continuation] if x).strip()
        score = len(blob)
        score += 40 if continuation else 0
        score -= 80 * len(re.findall(r"[脳渭鈥脦膹藛蠁�]", blob))
        return score

    def _tails_look_duplicate(t1: str, t2: str) -> bool:
        if t1 == t2:
            return True
        # Similar descriptions can differ only by a sign, unit or condition.
        # Allow a longer copy only for a visibly corrupt trailing fragment.
        short, long = sorted((t1, t2), key=len)
        if not short.endswith(".") or not long.startswith(short + " "):
            return False
        extra = long[len(short):]
        return bool(re.search(r"[鈥�]", extra)) and not re.search(r"[\d$=+\-−%]", extra)

    def _image_ident(line: str) -> tuple[str, str] | None:
        m = image_re.match((line or "").strip())
        if not m:
            return None
        alt = _normalize_text(m.group(1) or "").strip()
        m2 = re.match(r"^(Figure|Table)\s+([A-Za-z0-9]+)\b", alt, re.IGNORECASE)
        if not m2:
            return None
        return (m2.group(1) or "").strip().lower(), (m2.group(2) or "").strip()

    def _asset_above(idx: int) -> str:
        prior = next((s for s in reversed(lines[max(0, idx-3):idx]) if s.strip()), "")
        match = image_re.fullmatch(prior)
        return prior.partition("](")[2].rstrip() if match else ""

    drop: set[int] = set()
    caption_idxs = [i for i, ln in enumerate(lines) if _caption_key(ln) is not None]
    for pos, i in enumerate(caption_idxs):
        if i in drop:
            continue
        key_i = _caption_key(lines[i])
        if key_i is None:
            continue
        for j in caption_idxs[pos + 1 :]:
            if j - i > 12 or any(_POST_REFERENCE_PAGE_MARKER_RE.match(ln) for ln in lines[i + 1:j]):
                break
            if j in drop:
                continue
            key_j = _caption_key(lines[j])
            if key_j is None:
                continue
            if key_j[:2] != key_i[:2]:
                continue
            if not _tails_look_duplicate(key_i[2], key_j[2]):
                continue
            # Panels may share an entire caption. Each distinct crop
            # still needs its own link to that caption in the reader.
            first, second = _asset_above(i), _asset_above(j)
            if first and second and first != second:
                continue
            kind, ident, _ = key_i
            matching_images = [
                k
                for k in range(i + 1, j)
                if _image_ident(lines[k]) == (kind, ident)
            ]
            if matching_images:
                drop.add(i)
            else:
                if _caption_quality(j) >= _caption_quality(i):
                    drop.add(i)
                else:
                    drop.add(j)
            break

    if not drop:
        return md
    return "\n".join(ln for idx, ln in enumerate(lines) if idx not in drop)


def _normalize_plural_figure_reference_lines(md: str) -> str:
    if not md:
        return md
    out = md
    out = re.sub(r"(?mi)^\s*\*\*Figure s\.\*\*\s*", "Figures ", out)
    out = re.sub(r"(?mi)^\s*\*\*Figures\.\*\*\s*", "Figures ", out)
    return out


def _fill_empty_image_alt_from_following_caption(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    image_re = re.compile(r"^\s*!\[\s*\]\(([^)]+)\)\s*$")
    caption_re = re.compile(r"^\s*\*\*(Figure|Table)\s+([A-Za-z0-9]+)\.\*\*")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m_img = image_re.match(line)
        if not m_img:
            out.append(line)
            i += 1
            continue
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines):
            m_cap = caption_re.match(lines[j].strip())
            if m_cap:
                kind = m_cap.group(1)
                ident = m_cap.group(2)
                out.append(f"![{kind} {ident}]({m_img.group(1)})")
                i += 1
                continue
        out.append(line)
        i += 1
    return "\n".join(out)


def _tighten_image_caption_spacing(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    image_re = re.compile(r"^\s*!\[[^\]]*\]\([^)]+\)\s*$")
    caption_re = re.compile(r"^\s*\*\*(?:Figure|Table)\s+[A-Za-z0-9]+\.\*\*")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        if not image_re.match(line):
            i += 1
            continue
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines) and caption_re.match(lines[j].strip()):
            out.append("")
            i = j
            continue
        i += 1
    return "\n".join(out)


def _pull_images_to_matching_previous_captions(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    image_re = re.compile(r"^\s*!\[(Figure|Table)\s+([A-Za-z0-9]+)\]\([^)]+\)\s*$")
    caption_re = re.compile(r"^\s*\*\*(Figure|Table)\s+([A-Za-z0-9]+)\.\*\*")
    page_marker_re = re.compile(r"^\s*<!--\s*kb_page:\s*\d{1,5}\s*-->\s*$", re.IGNORECASE)
    heading_re = re.compile(r"^\s*#{1,6}\s+")
    table_re = re.compile(r"^\s*\|")

    def _has_matching_caption_below(start: int, kind: str, ident: str) -> bool:
        non_empty = 0
        j = start + 1
        while j < len(lines):
            raw = lines[j] or ""
            s = raw.strip()
            if not s:
                j += 1
                continue
            if page_marker_re.match(raw):
                return False
            if heading_re.match(raw) or image_re.match(raw) or table_re.match(raw):
                return False
            m_cap = caption_re.match(s)
            if m_cap:
                return m_cap.group(1).lower() == kind and m_cap.group(2).lower() == ident
            non_empty += 1
            if non_empty > 2:
                return False
            j += 1
        return False

    changed = False
    i = 0
    while i < len(lines):
        raw = lines[i] or ""
        m_img = image_re.match(raw)
        if not m_img:
            i += 1
            continue
        kind = (m_img.group(1) or "").strip().lower()
        ident = (m_img.group(2) or "").strip().lower()
        if _has_matching_caption_below(i, kind, ident):
            i += 1
            continue

        non_empty = 0
        cap_idx = None
        j = i - 1
        while j >= 0:
            prev_raw = lines[j] or ""
            s = prev_raw.strip()
            if not s:
                j -= 1
                continue
            if page_marker_re.match(prev_raw):
                break
            if image_re.match(prev_raw) or heading_re.match(prev_raw) or table_re.match(prev_raw):
                break
            m_cap = caption_re.match(s)
            if m_cap:
                if m_cap.group(1).lower() == kind and m_cap.group(2).lower() == ident:
                    cap_idx = j
                break
            non_empty += 1
            if non_empty > 6:
                break
            j -= 1

        if cap_idx is None or i <= cap_idx + 1:
            i += 1
            continue

        image_line = lines.pop(i)
        lines.insert(cap_idx, image_line)
        changed = True
        i = cap_idx + 1

    if not changed:
        return md
    return "\n".join(lines)


def _merge_figure_panel_continuations_into_captions(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    image_re = re.compile(r"^\s*!\[[^\]]*\]\([^)]+\)\s*$")
    caption_re = re.compile(r"^\s*\*\*(Figure|Table)\s+([A-Za-z0-9]+)\.\*\*\s*(.*)$", re.IGNORECASE)
    heading_re = re.compile(r"^\s*#{1,6}\s+")
    table_re = re.compile(r"^\s*\|")
    # A flattened variable such as "A L > 1" is not a panel label.
    panel_marker_re = re.compile(r"(?<![A-Za-z0-9])([A-Ga-g])\s+(?=[A-Z][A-Za-z])")
    panel_prefix_re = re.compile(r"^(?:\(?\s*[A-Ga-g]\s*\)?|\*\*\s*[A-Ga-g]\s*\*\*)\s+(?=[A-Z][A-Za-z])")
    suffix_re = re.compile(
        r"\b(?:the\s+following|following|these|such)\s+"
        r"(?:advantages|benefits|features|properties|steps|modules|equations?|operations|results)\b",
        re.IGNORECASE,
    )
    trailing_body_re = re.compile(
        r"(?<=[.?!])\s+(?=(?:Benefiting|Compared|Consequently|Therefore|Thus|Here|Our|We|This|These|Accordingly|Meanwhile|Finally|Notably|Specifically)\b)"
    )

    def _is_body_line(raw: str) -> bool:
        st = (raw or "").strip()
        if not st:
            return False
        if image_re.match(st) or caption_re.match(st) or heading_re.match(st) or table_re.match(st):
            return False
        if re.match(r"^\s*```", st) or st == "$$":
            return False
        return True

    def _next_non_empty(start: int) -> int:
        idx = start
        while idx < len(lines):
            if str(lines[idx] or "").strip():
                return idx
            idx += 1
        return len(lines)

    def _append_to_caption(caption_line: str, continuation: str) -> str:
        cap = str(caption_line or "").rstrip()
        cont = re.sub(r"\s+", " ", _normalize_text(continuation or "")).strip(" -")
        if not cap or not cont:
            return cap or cont
        cap_norm = _normalize_text(cap).lower()
        cont_norm = cont.lower()
        if cont_norm and cont_norm in cap_norm:
            return cap
        joiner = " " if cap.endswith((".", "!", "?", ";", ":")) else ". "
        return f"{cap}{joiner}{cont}".rstrip()

    def _join_body_parts(prefix: str, suffix: str) -> str:
        left = re.sub(r"\s+", " ", _normalize_text(prefix or "")).strip()
        right = re.sub(r"\s+", " ", _normalize_text(suffix or "")).strip(" ,;:")
        if not left:
            body = right
        elif not right:
            body = left
        elif left.endswith("-"):
            body = left[:-1] + right
        else:
            body = f"{left} {right}"
        body = re.sub(r"\s+([,.;:])", r"\1", body)
        return body.strip()

    def _looks_like_panel_continuation(raw: str) -> bool:
        text = re.sub(r"\s+", " ", _normalize_text(raw or "")).strip()
        if len(text) < 16:
            return False
        if panel_prefix_re.match(text):
            return True
        letters = [str(m.group(1) or "").lower() for m in panel_marker_re.finditer(text)]
        return len(set(letter for letter in letters if letter)) >= 2

    def _extract_embedded_panel_segment(raw: str) -> tuple[str, str, str] | None:
        text = re.sub(r"\s+", " ", _normalize_text(raw or "")).strip()
        if len(text) < 24:
            return None
        markers = list(panel_marker_re.finditer(text))
        marker_letters = [str(m.group(1) or "").lower() for m in markers if str(m.group(1) or "").strip()]
        if len(set(marker_letters)) < 2:
            return None
        start = int(markers[0].start())
        second_pos = int(markers[1].start())
        suffix_match = suffix_re.search(text[second_pos:])
        segment_end = len(text)
        if suffix_match:
            segment_end = second_pos + int(suffix_match.start())
        prefix = text[:start].rstrip()
        segment = text[start:segment_end].strip(" -:;,")
        suffix = text[segment_end:].lstrip(" ,;:")
        if len(segment) < 20:
            return None
        segment_letters = [
            str(m.group(1) or "").lower()
            for m in panel_marker_re.finditer(segment)
            if str(m.group(1) or "").strip()
        ]
        if len(set(segment_letters)) < 2:
            return None
        last_marker = list(panel_marker_re.finditer(segment))[-1]
        last_tail = segment[int(last_marker.start()) :]
        trailing_match = trailing_body_re.search(last_tail)
        if trailing_match:
            split_at = int(last_marker.start()) + int(trailing_match.start())
            trailing = segment[split_at:].strip()
            segment = segment[:split_at].rstrip()
            if suffix and re.match(r"(?i)^(?:the\s+following|following)\b", suffix):
                suffix = f"{suffix} {trailing}".strip()
            else:
                suffix = f"{trailing} {suffix}".strip() if suffix else trailing
        if prefix and (not suffix) and (not re.search(r"[.!?:;]$", prefix)):
            return None
        return prefix, segment, suffix

    changed = False

    for idx, raw in enumerate(lines):
        if not caption_re.match((raw or "").strip()):
            continue
        next_idx = _next_non_empty(idx + 1)
        if next_idx >= len(lines) or not _is_body_line(lines[next_idx]):
            continue
        if not _looks_like_panel_continuation(lines[next_idx]):
            continue
        merged = _append_to_caption(lines[idx], lines[next_idx])
        if merged == lines[idx]:
            continue
        lines[idx] = merged
        lines[next_idx] = ""
        changed = True

    for idx, raw in enumerate(lines):
        if not _is_body_line(raw):
            continue
        image_idx = _next_non_empty(idx + 1)
        if image_idx >= len(lines) or not image_re.match((lines[image_idx] or "").strip()):
            continue
        caption_idx = _next_non_empty(image_idx + 1)
        if caption_idx >= len(lines) or not caption_re.match((lines[caption_idx] or "").strip()):
            continue
        extracted = _extract_embedded_panel_segment(raw)
        if not extracted:
            continue
        prefix, segment, suffix = extracted
        merged = _append_to_caption(lines[caption_idx], segment)
        if merged == lines[caption_idx]:
            continue
        lines[idx] = _join_body_parts(prefix, suffix)
        lines[caption_idx] = merged
        changed = True

    if not changed:
        return md

    out: list[str] = []
    blank_run = 0
    for line in lines:
        if str(line or "").strip():
            blank_run = 0
            out.append(line)
            continue
        blank_run += 1
        if blank_run <= 2:
            out.append("")
    return "\n".join(out)


def _normalize_structural_labels(md: str) -> str:
    if not md:
        return md
    replacements = {
        r"(?mi)^#{1,6}\s+A\s+B\s+S\s+T\s+R\s+A\s+C\s+T\s*$": "## Abstract",
        r"(?mi)^#{1,6}\s+R\s+E\s+F\s+E\s+R\s+E\s+N\s+C\s+E\s+S\s*$": "## References",
        r"(?mi)^#{1,6}\s+K\s+E\s+Y\s+W\s+O\s+R\s+D\s+S\s*$": "## Keywords",
    }
    out = md
    for pat, repl in replacements.items():
        out = re.sub(pat, repl, out)
    return out


def _strip_early_reader_service_blocks(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    main_title = ""
    title_seen = False
    i = 0
    while i < len(lines):
        st = str(lines[i] or "").strip()
        if not main_title and re.match(r"^#\s+\S", st):
            main_title = _normalize_text(_strip_heading_marks(st)).strip().lower()

        if i < 40 and re.match(r"(?i)^to\s+cite\s+this\s+article:", st):
            i += 1
            continue
        if i < 40 and re.match(r"(?i)^view\s+the\s+\[?article\s+online\]?", st):
            i += 1
            continue
        if i < 40 and st.startswith("![") and ("advertisement" in st.lower() or "ampheia" in st.lower()):
            i += 1
            continue

        if i < 40 and re.match(r"(?i)^#{1,6}\s+you\s+may\s+also\s+like\s*$", st):
            i += 1
            while i < len(lines):
                cur = str(lines[i] or "").strip()
                if not cur:
                    i += 1
                    continue
                if cur.startswith("![") and ("advertisement" in cur.lower() or "ampheia" in cur.lower()):
                    i += 1
                    continue
                if re.match(r"^#{1,6}\s+", cur):
                    title = _normalize_text(_strip_heading_marks(cur)).strip().lower()
                    if (main_title and title == main_title) or _looks_like_real_section_heading(cur):
                        break
                i += 1
            continue

        if re.match(r"^#{1,6}\s+\S", st):
            norm_title = _normalize_text(_strip_heading_marks(st)).strip().lower()
            if main_title and norm_title == main_title:
                if title_seen and i < 40:
                    i += 1
                    continue
                title_seen = True

        out.append(lines[i])
        i += 1
    return "\n".join(out)


def _strip_frontmatter_metadata_lines(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    for idx, line in enumerate(lines):
        st = line.strip()
        # A selected page may start in the middle of a paper. Its first 30
        # lines can already include numbered authors, years and identifiers.
        if idx >= 30 or _is_references_heading_line(st):
            out.extend(lines[idx:])
            break
        if re.match(r"^#{1,6}\s+", st) and _looks_like_real_section_heading(st):
            out.append(line)
            continue
        # The opening document heading may contain three pairs of
        # capitalized words, just like an unpunctuated list of authors.
        if (re.fullmatch(r"# [A-Z][A-Za-z :\-]{14,239}", st)
                and re.search(r"\b(?:for|by|at|from|in|on|of|with|using|via|to)\b", st, re.I)
                and not any(s.strip() and not s.lstrip().startswith("<!--") for s in out)):
            out.append(line)
            continue
        if _looks_like_frontmatter_metadata_line(st) and not _looks_like_substantial_body_paragraph(st):
            continue
        if st == "---":
            continue
        out.append(line)
    return "\n".join(out)


def _demote_panel_headings(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    for line in lines:
        m = re.match(r"^(#{2,6})\s+(.+)$", line)
        if not m:
            out.append(line)
            continue
        title = (m.group(2) or "").strip()
        if re.match(r"^[a-z]\s+[A-Z][A-Za-z0-9].{3,120}$", title):
            out.append(title)
            continue
        out.append(line)
    return "\n".join(out)


def _rebalance_custom_headings_within_structural_sections(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    current_structural_level: int | None = None
    for line in lines:
        m = re.match(r"^(#{1,6})\s+(.+)$", line)
        if not m:
            out.append(line)
            continue
        level = len(m.group(1))
        title = (m.group(2) or "").strip()
        is_numbered = _parse_numbered_heading_level(title) is not None
        is_appendix = _parse_appendix_heading_level(title) is not None
        is_structural = _is_common_section_heading(title)

        if is_structural or is_numbered or is_appendix:
            current_structural_level = level
            out.append(line)
            continue

        if current_structural_level is not None:
            if level <= current_structural_level:
                new_level = min(6, current_structural_level + 1)
                out.append("#" * new_level + " " + title)
                continue
            if level > current_structural_level + 1:
                out.append("#" * min(6, current_structural_level + 1) + " " + title)
                continue
        out.append(line)
    return "\n".join(out)


def _drop_empty_figure_duplicate_headings(md: str) -> str:
    if not md:
        return md

    stop_words = {
        "the", "and", "for", "with", "from", "into", "onto", "this", "that", "these", "those",
        "reported", "their", "then", "than", "while", "where", "which", "using", "used", "use",
        "over", "under", "between", "through", "about", "network",
    }

    def _title_words(text: str) -> set[str]:
        norm = _normalize_text(text or "").lower()
        words = re.findall(r"[a-z]{4,}", norm)
        return {w for w in words if w not in stop_words}

    def _looks_custom_heading(title: str) -> bool:
        if not title:
            return False
        if _is_common_section_heading(title):
            return False
        if _parse_numbered_heading_level(title) is not None:
            return False
        if _parse_appendix_heading_level(title) is not None:
            return False
        if _is_caption_heading_text(title):
            return False
        return True

    lines = md.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^(#{1,6})\s+(.+)$", line)
        if not m:
            out.append(line)
            i += 1
            continue
        if i == 0:
            out.append(line)
            i += 1
            continue

        title = (m.group(2) or "").strip()
        title_words = _title_words(title)
        if not _looks_custom_heading(title) or len(title_words) < 3:
            out.append(line)
            i += 1
            continue

        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j >= len(lines):
            out.append(line)
            i += 1
            continue
        first_following = (lines[j] or "").strip()
        if not (
            re.match(r"^#{1,6}\s+", first_following)
            or first_following.startswith("![")
            or re.match(r"^\*\*(?:Figure|Fig\.?|Table)\b", first_following, re.IGNORECASE)
        ):
            out.append(line)
            i += 1
            continue

        level = len(m.group(1))
        if level == 1 and i <= 8:
            if _looks_custom_heading(title):
                out.append(line)
                i += 1
                continue
            following_heading = re.match(r"^#{1,6}\s+(.+)$", first_following)
            following_title = (following_heading.group(1) or "").strip() if following_heading else ""
            if following_title and (
                _is_common_section_heading(following_title)
                or _parse_numbered_heading_level(following_title) is not None
            ):
                out.append(line)
                i += 1
                continue

        window_end = min(len(lines), i + 40)
        saw_image = False
        duplicate_caption = False
        for k in range(j, window_end):
            st = (lines[k] or "").strip()
            if not st:
                continue
            if st.startswith("!["):
                saw_image = True
                continue
            if re.match(r"^#{1,6}\s+", st):
                if k == j:
                    continue
                continue
            if re.match(r"^\*\*(?:Figure|Fig\.?|Table)\b", st, re.IGNORECASE):
                cand_words = _title_words(st)
                if len(cand_words) >= 3:
                    overlap = len(title_words & cand_words)
                    if overlap >= 3 and overlap / max(1, len(title_words)) >= 0.5:
                        duplicate_caption = True
                continue
            cand_words = _title_words(st)
            if len(cand_words) < 3:
                continue
            overlap = len(title_words & cand_words)
            if overlap >= 3 and overlap / max(1, len(title_words)) >= 0.5:
                duplicate_caption = True
        if saw_image and duplicate_caption:
            i += 1
            continue

        out.append(line)
        i += 1
    return "\n".join(out)


def _cleanup_author_superscript_noise(md: str) -> str:
    if not md:
        return md
    def _digits_only(raw: str) -> str:
        return re.sub(r"\s+", "", raw or "")
    out = md
    out = re.sub(r"\$\^\{ID\s*([0-9,\s]+)\}\$", lambda m: "$^{" + _digits_only(m.group(1)) + "}$", out)
    out = re.sub(r"\^\{ID\s*([0-9,\s]+)\}", lambda m: "^{" + _digits_only(m.group(1)) + "}", out)
    return out


def _strip_heading_marks(line: str) -> str:
    return re.sub(r"^\s*#{1,6}\s+", "", str(line or "").strip()).strip()


def _normalize_spaced_abstract_heading(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    spaced_abstract_re = re.compile(r"^(?:#\s*){0,6}A\s*B\s*S\s*T\s*R\s*A\s*C\s*T$", re.IGNORECASE)
    for line in lines:
        st = str(line or "").strip()
        if spaced_abstract_re.match(st):
            out.append("## Abstract")
            continue
        out.append(line)
    return "\n".join(out)


def _looks_like_frontmatter_label(text: str) -> bool:
    low = _normalize_text(text or "").strip().lower()
    if not low:
        return False
    return low in {
        "article",
        "review",
        "letter",
        "full length article",
        "research article",
        "brief communication",
        "article info",
    }


def _looks_like_title_shell_heading(line: str) -> bool:
    title = _strip_heading_marks(line)
    if not title:
        return False
    if _looks_like_frontmatter_label(title):
        return True
    if _is_journal_metadata_heading(title):
        return True
    if _is_common_section_heading(title):
        return False
    if _parse_numbered_heading_level(title) is not None:
        return False
    if _parse_appendix_heading_level(title) is not None:
        return False
    if re.match(r"^(?:[IVXLC]+)\.\s+[A-Z]", title):
        return False
    if re.match(r"^(?:figure|table)\b", title, flags=re.IGNORECASE):
        return False
    words = re.findall(r"[A-Za-z]{3,}", title)
    return bool(len(words) >= 5 and len(title) >= 40)


def _looks_like_real_section_heading(line: str) -> bool:
    title = _strip_heading_marks(line)
    if not title:
        return False
    if _is_common_section_heading(title):
        return True
    if _parse_numbered_heading_level(title) is not None:
        return True
    if _parse_appendix_heading_level(title) is not None:
        return True
    if re.match(r"^(?:[IVXLC]+)\.\s+[A-Z]", title):
        return True
    return False


def _looks_like_substantial_body_paragraph(text: str) -> bool:
    st = _normalize_text(text or "").strip()
    if len(st) < 120:
        return False
    if st.startswith("![") or st.startswith("|"):
        return False
    return bool(re.search(r"[A-Za-z]{4,}", st))


def _section_heading_core(line: str) -> str:
    title = _strip_heading_marks(line)
    title = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", title)
    title = re.sub(r"^[IVXLC]+\.\s+", "", title, flags=re.IGNORECASE)
    return _normalize_text(title).strip().lower()


def _looks_like_post_intro_section_heading(line: str) -> bool:
    core = _section_heading_core(line)
    if not core:
        return False
    generic_patterns = (
        r"^background$",
        r"^related work$",
        r"^preliminar(?:y|ies)$",
        r"^methods?$",
        r"^materials?\s+and\s+methods?$",
        r"^methodology$",
        r"^experimental(?:\s+setup)?$",
        r"^experiments?$",
        r"^results?(?:\s+and\s+discussion)?$",
        r"^discussion$",
        r"^implementation details$",
        r"^theoretical analysis$",
    )
    return any(re.match(pattern, core, flags=re.IGNORECASE) for pattern in generic_patterns)


def _looks_like_frontmatter_metadata_line(text: str) -> bool:
    st = _normalize_text(text or "").strip()
    if not st or (st.startswith("|") and st.endswith("|")):
        return False
    if _looks_like_author_name_line(st, page_index=0, y0=0.0, page_height=1000.0):
        return True
    low = st.lower()
    if re.match(r"^https?://doi\.org/\S+$", st, flags=re.IGNORECASE):
        return True
    if re.match(r"^doi:\S+$", st, flags=re.IGNORECASE):
        return True
    if re.match(r"^(?:published online|received|accepted):\s+.+$", st, flags=re.IGNORECASE):
        return True
    if low == "article" or low == "check for updates":
        return True
    if low.startswith("*ocis codes:*") or low.startswith("ocis codes:"):
        return True
    if re.match(r"^(?:©\s*)?\d{4}\s+optical society of america\.?$", st, flags=re.IGNORECASE):
        return True
    if re.match(r"^optics\s*&\s*laser\s*technology\s+\d+\s*\(\d{4}\)\s*\d+$", st, flags=re.IGNORECASE):
        return True
    if re.match(r"^vol\.\s*\d+\s*,\s*no\.\s*\d+\s*\|.*optics\s+express.*$", st, flags=re.IGNORECASE):
        return True
    return False


def _insert_missing_abstract_heading(md: str) -> str:
    if not md or starts_after_first_page(md):
        return md
    if re.search(r"(?mi)^#{1,6}\s+Abstract\s*$", md):
        return md
    lines = md.splitlines()
    out: list[str] = []
    inserted = False
    first_real_section_seen = False
    long_para_re = re.compile(r"[A-Za-z]{4,}")
    for idx, line in enumerate(lines):
        st = line.strip()
        if starts_after_first_page(st):
            out.extend(lines[idx:])
            break
        if re.match(r"^#{1,6}\s+", st) and _looks_like_real_section_heading(st) and (not _looks_like_title_shell_heading(st)):
            first_real_section_seen = True
        if (
            (not inserted)
            and (not first_real_section_seen)
            and idx > 0
            and len(st) >= 240
            and long_para_re.search(st)
            and not st.startswith("![")
            and not st.startswith("|")
            and not _is_caption_heading_text(st.lstrip("*_"))
        ):
            prev_nonempty = next((x.strip() for x in reversed(out) if x.strip()), "")
            if prev_nonempty and (
                re.match(r"^(?:#\s+.+|.+\$\^\{?.+|.+&.+|Published online:.*)$", prev_nonempty)
                or _looks_like_title_shell_heading(prev_nonempty)
                or _looks_like_frontmatter_label(prev_nonempty)
                or _looks_like_frontmatter_metadata_line(prev_nonempty)
            ):
                out.append("## Abstract")
                out.append("")
                inserted = True
        out.append(line)
    return "\n".join(out)


def _insert_missing_introduction_heading(md: str) -> str:
    if not md:
        return md
    if re.search(r"(?mi)^#{1,6}\s*(?:\d+(?:\.\d+)*\.?\s+|[IVXLC]+\.\s+)?Introduction\s*$", md):
        return md
    lines = md.splitlines()
    abstract_idx = -1
    for idx, line in enumerate(lines):
        if re.match(r"(?i)^\s*#{1,6}\s+Abstract\s*$", str(line or "").strip()):
            abstract_idx = idx
            break
    if abstract_idx < 0:
        return md

    first_real_section_idx = -1
    for idx in range(abstract_idx + 1, len(lines)):
        st = str(lines[idx] or "").strip()
        if re.match(r"^#{1,6}\s+", st) and _looks_like_real_section_heading(st):
            first_real_section_idx = idx
            break
    if first_real_section_idx < 0:
        return md
    if not _looks_like_post_intro_section_heading(lines[first_real_section_idx]):
        return md

    paras: list[tuple[int, str]] = []
    i = abstract_idx + 1
    while i < first_real_section_idx:
        st = str(lines[i] or "").strip()
        if (not st) or re.match(r"^#{1,6}\s+", st):
            i += 1
            continue
        start_idx = i
        buf: list[str] = []
        while i < first_real_section_idx:
            cur = str(lines[i] or "").strip()
            if not cur or re.match(r"^#{1,6}\s+", cur):
                break
            if cur.startswith("![") or cur.startswith("|") or cur.startswith("**Figure"):
                break
            buf.append(cur)
            i += 1
        para = re.sub(r"\s+", " ", " ".join(buf)).strip()
        if _looks_like_substantial_body_paragraph(para):
            paras.append((start_idx, para))
        i += 1
    if len(paras) < 2:
        return md

    intro_idx = paras[1][0]
    out = list(lines)
    insertion: list[str] = []
    if intro_idx > 0 and str(out[intro_idx - 1] or "").strip():
        insertion.append("")
    insertion.extend(["## Introduction", ""])
    out[intro_idx:intro_idx] = insertion
    return "\n".join(out)


def _drop_abstract_leading_metadata_lines(md: str) -> str:
    if not md:
        return md

    aff_kw_re = re.compile(
        r"\b("
        r"dept\.?|department|school|college|university|institute|laborator(?:y|ies)|"
        r"faculty|hospital|centre|center|orcid|e-?mail|correspond(?:ing)?\s+author|"
        r"equal\s+contribution|affiliation"
        r")\b",
        re.IGNORECASE,
    )
    lead_marker_re = re.compile(r"^(?:\$\^\{[^}]{1,20}\}\$|\^\{[^}]{1,20}\}|[*\u2020\u2021\u00a7#]+)\s*")
    abstract_heading_re = re.compile(r"^#{1,6}\s+Abstract\s*$", re.IGNORECASE)

    def _looks_like_abstract_metadata_line(text: str) -> bool:
        st = _normalize_text(text or "").strip()
        if not st:
            return False
        if re.match(r"^\*{0,2}\s*abstract\b", st, re.IGNORECASE):
            return False
        if re.match(r"^\*{0,2}\s*index\s+terms?\b", st, re.IGNORECASE):
            return False
        if st.startswith("![") or st.startswith("|") or re.match(r"^#{1,6}\s+", st):
            return False

        compact = lead_marker_re.sub("", st).strip()
        has_aff_kw = bool(aff_kw_re.search(compact))
        has_email = ("@" in compact) or bool(re.search(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", compact))
        has_semicolon_block = compact.count(";") >= 2
        has_many_markers = len(re.findall(r"\$\^\{[^}]{1,20}\}\$|\^\{[^}]{1,20}\}", st)) >= 2
        starts_like_affiliation = bool(re.match(r"^(?:dept\.?|department|school|college|university|institute|laborator(?:y|ies)|faculty|hospital|centre|center)\b", compact, re.IGNORECASE))

        if has_email:
            return True
        if has_aff_kw and (has_many_markers or has_semicolon_block or starts_like_affiliation):
            return True
        return False

    lines = md.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        if not abstract_heading_re.match((line or "").strip()):
            i += 1
            continue

        i += 1
        while i < len(lines) and not (lines[i] or "").strip():
            out.append(lines[i])
            i += 1

        while i < len(lines):
            st = (lines[i] or "").strip()
            if not st:
                out.append(lines[i])
                i += 1
                continue
            if _looks_like_abstract_metadata_line(st):
                i += 1
                continue
            break
        continue

    return "\n".join(out)


def _promote_known_plain_subheadings(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    in_fence = False
    in_math = False
    in_refs = False
    heading_re = re.compile(r"^\s*#{1,6}\s+")
    structural_re = re.compile(r"^\s*(?:!\[[^\]]*\]\([^)]+\)|\||```|\$\$)")
    known_titles = {
        "deep feature fusion",
        "noise modeling of spad arrays",
        "noise parameter calibration",
        "network structure",
        "network training",
        "image reconstruction",
        "loss function",
        "shallow feature extraction",
        "data availability",
        "code availability",
        "competing interests",
        "author contributions",
        "additional information",
    }

    def _next_nonempty(idx: int) -> str:
        j = idx + 1
        while j < len(lines):
            st = str(lines[j] or "").strip()
            if st:
                return st
            j += 1
        return ""

    for idx, line in enumerate(lines):
        st = str(line or "").strip()
        if re.match(r"^\s*```", line):
            in_fence = not in_fence
            out.append(line)
            continue
        if st == "$$":
            in_math = not in_math
            out.append(line)
            continue
        if _is_references_heading_line(st):
            in_refs = True
            out.append(line)
            continue
        if in_refs and _is_post_references_resume_heading_line(st):
            in_refs = False
        if in_fence or in_math or in_refs:
            out.append(line)
            continue
        if (not st) or heading_re.match(st) or structural_re.match(st):
            out.append(line)
            continue
        if len(st) > 80:
            out.append(line)
            continue
        low = _normalize_text(st).strip().lower()
        if low not in known_titles:
            out.append(line)
            continue
        nxt = _next_nonempty(idx)
        if (not nxt) or heading_re.match(nxt) or structural_re.match(nxt):
            out.append(line)
            continue
        out.append(f"### {st}")
    return "\n".join(out)


def _move_early_references_block_to_end(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    ref_re = re.compile(r"^##\s+References\s*$", re.IGNORECASE)
    body_heading_re = re.compile(
        r"^##\s+(?:\d+(?:\.\d+)*\.?\s+.+|Introduction|Background|Related Work|Methods?|Results?|Discussion|Conclusion)\b",
        re.IGNORECASE,
    )
    ref_idx = next((i for i, ln in enumerate(lines) if ref_re.match(ln.strip())), None)
    if ref_idx is None:
        return md
    first_body_idx = next((i for i, ln in enumerate(lines) if body_heading_re.match(ln.strip())), None)
    if first_body_idx is None or ref_idx > first_body_idx:
        return md
    end_idx = None
    for i in range(ref_idx + 1, len(lines)):
        if body_heading_re.match(lines[i].strip()):
            end_idx = i
            break
    if end_idx is None or not can_relocate_early_references(lines, ref_idx, end_idx):
        return md
    ref_payload_n = sum(1 for ln in lines[ref_idx + 1 : end_idx] if re.match(r"^\[\d{1,4}\]", ln.strip()))
    if ref_payload_n < 5:
        return md
    moved = lines[ref_idx:end_idx]
    kept = lines[:ref_idx] + lines[end_idx:]
    while kept and not kept[-1].strip():
        kept.pop()
    if kept:
        kept.append("")
    kept.extend(moved)
    return "\n".join(kept)


def _fix_known_safe_ocr_terms(md: str) -> str:
    if not md:
        return md
    lines = md.splitlines()
    out: list[str] = []
    in_fence = False
    in_math = False
    caption_line_re = re.compile(r"^\s*\*\*(?:Figure|Table)\s+[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)?\.\*\*", re.IGNORECASE)
    safe_prefix_re = re.compile(
        r"\b("
        r"anti|be|co|de|inter|intra|macro|micro|multi|non|over|post|pre|re|semi|sub|super|trans|ultra|un|under"
        r")-\s+([a-z]{3,})\b",
        flags=re.IGNORECASE,
    )

    def _fix_safe_split_prefix_words(text: str) -> str:
        return safe_prefix_re.sub(lambda m: f"{m.group(1)}{m.group(2)}", text)

    replacements = {
        "EffciientSCI": "EfficientSCI",
    }

    for line in lines:
        if re.match(r"^\s*```", line):
            in_fence = not in_fence
            out.append(line)
            continue
        st = line.strip()
        if st == "$$":
            in_math = not in_math
            out.append(line)
            continue
        if in_fence or in_math:
            out.append(line)
            continue

        fixed = str(line)
        for src, dst in replacements.items():
            fixed = fixed.replace(src, dst)
        fixed = _fix_safe_split_prefix_words(fixed)
        fixed = _repair_common_ocr_word_splits(fixed)
        if caption_line_re.match(fixed.strip()):
            fixed = _normalize_caption_panel_ranges(fixed)
            fixed = re.sub(r"\s+([,.;:])", r"\1", fixed)
        out.append(fixed)

    return "\n".join(out)

_POST_REFERENCE_PAGE_MARKER_RE = re.compile(
    r"^\s*<!--\s*kb_page:\s*\d{1,5}\s*-->\s*$",
    re.IGNORECASE,
)
_POST_REFERENCE_PAGE_MARKER_TOKEN_RE = re.compile(
    r"<!--\s*kb_page:\s*\d{1,5}\s*-->",
    re.IGNORECASE,
)
_POST_REFERENCE_ENTRY_RE = re.compile(
    r"^\s*(?:\[\s*\d{1,4}\s*\]|\d{1,4}\.)\s+\S+",
)
_POST_REFERENCE_BIO_RE = re.compile(
    r"(?:"
    r"^(?:\*\*|__)[^*_\n]{2,100}(?:\*\*|__)\s+(?:received|earned|obtained)\b"
    r"|\breceived\s+(?:his|her|their|a|the)\b[^\n]{0,120}\bdegree\b"
    r"|\b(?:his|her|their)\s+research\s+interests?\s+include\b"
    r")",
    re.IGNORECASE | re.MULTILINE,
)
_POST_REFERENCE_BIO_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+)?(?:Author\s+Biograph(?:y|ies)|About\s+the\s+Authors?)\s*$",
    re.IGNORECASE,
)


def _normalize_page_marker_block_spacing(md: str) -> str:
    """Keep physical-page markers as standalone Markdown blocks."""
    lines: list[str] = []
    for raw in str(md or "").splitlines():
        cursor = 0
        matches = list(_POST_REFERENCE_PAGE_MARKER_TOKEN_RE.finditer(raw))
        if not matches:
            lines.append(raw)
            continue
        for match in matches:
            before = str(raw[cursor : match.start()] or "").strip()
            if before:
                lines.append(before)
            lines.append(str(match.group(0) or "").strip())
            cursor = match.end()
        after = str(raw[cursor:] or "").strip()
        if after:
            lines.append(after)
    out: list[str] = []
    for raw in lines:
        marker = str(raw or "").strip()
        if not _POST_REFERENCE_PAGE_MARKER_RE.match(marker):
            out.append(raw)
            continue
        while out and not str(out[-1] or "").strip():
            out.pop()
        if out:
            out.append("")
        out.append(marker)
        out.append("")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _format_references_preserving_post_reference_pages(md: str) -> str:
    """Keep non-bibliography physical pages after a references tail intact."""
    normalized = re.sub(
        r"\s*(<!--\s*kb_page:\s*\d{1,5}\s*-->)\s*",
        lambda match: f"\n{str(match.group(1) or '').strip()}\n",
        str(md or ""),
        flags=re.IGNORECASE,
    ).strip()
    lines = normalized.splitlines()
    ref_i = next(
        (idx for idx, line in enumerate(lines) if _is_references_heading_line(line)),
        None,
    )
    scan_start = int(ref_i + 1) if ref_i is not None else 0
    min_ref_signal = 1 if ref_i is not None else 8
    ref_signal = 0
    for idx in range(scan_start, len(lines)):
        line = str(lines[idx] or "")
        if _POST_REFERENCE_ENTRY_RE.match(line):
            ref_signal += 1
            continue
        if ref_signal < min_ref_signal or not _POST_REFERENCE_PAGE_MARKER_RE.match(line):
            continue

        page_end = idx + 1
        while page_end < len(lines) and not _POST_REFERENCE_PAGE_MARKER_RE.match(lines[page_end]):
            page_end += 1
        page_lines = lines[idx + 1 : page_end]
        if any(_POST_REFERENCE_ENTRY_RE.match(str(item or "")) for item in page_lines):
            continue
        page_text = "\n".join(page_lines)
        has_bio_heading = any(
            _POST_REFERENCE_BIO_HEADING_RE.match(str(item or "").strip())
            for item in page_lines
        )
        if (not has_bio_heading) and (not _POST_REFERENCE_BIO_RE.search(page_text)):
            continue

        formatted_refs = _format_references("\n".join(lines[:idx])).rstrip()
        preserved_tail_lines = list(lines[idx:])
        first_content = next(
            (tail_idx for tail_idx, value in enumerate(preserved_tail_lines[1:], start=1) if str(value or "").strip()),
            len(preserved_tail_lines),
        )
        first_line = (
            str(preserved_tail_lines[first_content] or "").strip()
            if first_content < len(preserved_tail_lines)
            else ""
        )
        if _POST_REFERENCE_BIO_HEADING_RE.match(first_line):
            preserved_tail_lines[first_content] = "## Author Biographies"
        else:
            preserved_tail_lines[first_content:first_content] = ["## Author Biographies", ""]
        preserved_tail = "\n".join(preserved_tail_lines).lstrip("\n")
        if not formatted_refs:
            return preserved_tail
        return f"{formatted_refs}\n\n{preserved_tail}".rstrip()

    return _format_references(md)


def postprocess_markdown(md: str, *, notation_events: list[dict] | None = None) -> str:
    # ``$...$$^2$`` is two adjacent inline spans, not a display delimiter.
    # Resolve that established OCR shape before scanning for page math fences.
    md = normalize_adjacent_inline_math_superscripts(md)
    md = normalize_display_math_delimiter_lines(md)
    md = _cleanup_noise_lines(md)
    md = _drop_standalone_journal_metadata_lines(md)
    md = _drop_ocr_placeholder_lines(md)
    md = _fix_malformed_code_fences(md)
    md = _convert_caption_following_tabular_lines(md)
    md = _normalize_markdown_tables(md)
    md = _reflow_hard_wrapped_paragraphs(md)
    md = _split_inline_heading_markers(md)
    md = _split_inline_structural_heading_labels(md)
    md = restore_bare_tagged_display_math(md)
    md = normalize_adjacent_inline_math_superscripts(md)
    # ``fix_math_markdown`` is stateful. Keep its delimiter state within each
    # physical PDF page, then re-normalize and repair any delimiter it unwraps
    # before later plain-text cleanup scans the document.
    md = transform_markdown_pages(md, fix_math_markdown)
    md = normalize_display_math_delimiter_lines(md)
    md, _, _ = repair_page_display_math_boundaries(md, add_audit_marker=True)
    md = _normalize_math_for_typora(md)
    md = _cleanup_stray_latex_in_text(md)
    md = _fix_split_numbered_headings(md)
    md = _repair_split_roman_section_headings(md)
    md = _promote_document_title_line(md)
    md = _promote_bare_numbered_headings(md)
    md = _unwrap_math_wrapped_headings(md)
    md = _normalize_structural_labels(md)
    md = _strip_early_reader_service_blocks(md)
    md = _normalize_spaced_abstract_heading(md)
    md = _strip_frontmatter_metadata_lines(md)
    md = _cleanup_author_superscript_noise(md)
    md = _insert_missing_abstract_heading(md)
    md = _drop_abstract_leading_metadata_lines(md)
    md = _insert_missing_introduction_heading(md)
    md = _promote_known_plain_subheadings(md)
    md = _demote_formulaish_headings(md)
    md = _demote_questionnaire_answer_headings(md)
    md = _enforce_heading_policy(md)
    md = _demote_panel_headings(md)
    md = _rebalance_custom_headings_within_structural_sections(md)
    md = _drop_empty_figure_duplicate_headings(md)
    md = _extract_box_sidebars(md)
    md = _repair_dangling_heading_continuations(md)
    md = _format_references_preserving_post_reference_pages(md)
    md = _move_early_references_block_to_end(md)
    md = _repair_body_figure_reference_captions(md)
    md = _normalize_figure_caption_blocks(md)
    md = _dedupe_repeated_image_targets_within_page(md)
    md = _fill_empty_image_alt_from_following_caption(md)
    md = _tighten_image_caption_spacing(md)
    md = _dedupe_nearby_repeated_captions(md)
    md = _pull_images_to_matching_previous_captions(md)
    md = _tighten_image_caption_spacing(md)
    md = _merge_figure_panel_continuations_into_captions(md)
    md = _merge_obvious_body_continuation_lines(md)
    md = _repair_sentence_split_by_figure_blocks(md)
    md = _normalize_plural_figure_reference_lines(md)
    md = _normalize_body_citation_markers(md)
    md = _normalize_common_rendering_artifacts(md)
    md = _fix_known_safe_ocr_terms(md)
    md = _restore_inline_math_connector_boundaries(md)
    md = _split_inline_heading_markers(md)
    md = _normalize_page_marker_block_spacing(md)
    md, _ = repair_prose_fidelity(md, preserve_page_marker_spacing=True, notation_events=notation_events)
    md, _, _ = repair_page_display_math_boundaries(md, add_audit_marker=True)
    return md
