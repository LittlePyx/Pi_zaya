from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

from kb.reference_records import paragraph_records
from kb.reference_sections import HEADING, normalize_headings
from kb.source_filters import is_excluded_source_path

_REF_HEAD_RE = re.compile(
    r"^#{1,6}\s+(references(?:\s+and\s+(?:notes|links))?|bibliography)\b",
    re.IGNORECASE | re.MULTILINE,
)
_REF_START_BRACKET_RE = re.compile(r"^\[(\d{1,4})\]\s*(.*\S)?\s*$")
_REF_START_DOT_RE = re.compile(r"^(\d{1,4})\.\s+(.*\S)?\s*$")
_POST_REFERENCES_PLAIN_STOP_RE = re.compile(
    r"^(?:#{1,6}\s+)?(?:appendix|appendices|annex|"
    r"supplementary(?:\s+materials?)?|supplemental(?:\s+(?:information|materials?))?)\b",
    re.IGNORECASE,
)
_YEAR_ANY_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def _is_reference_map_post_references_stop_line(text: str) -> bool:
    st = (text or "").strip()
    if not st or _REF_HEAD_RE.match(st):
        return False
    if _POST_REFERENCES_PLAIN_STOP_RE.match(st):
        return True
    ref_start_match = bool(_REF_START_BRACKET_RE.match(st) or _REF_START_DOT_RE.match(st))
    if ref_start_match:
        return False
    if re.search(r"\bsupplement(?:ary|al)\s+(?:information|materials?)\b", st, re.IGNORECASE):
        return not re.search(r"\b(?:doi|arxiv|proc(?:eedings)?\.?)\b", st, re.IGNORECASE)
    if re.match(
        r"^[A-Z]\.\s+(?:appendix|additional|supplementary|supplemental|proof(?:s)?|derivation(?:s)?|"
        r"implementation(?:\s+details?)?|experiment(?:s)?|results?|ablation(?:s)?|details?|extra)\b",
        st,
        re.IGNORECASE,
    ):
        return True
    return False


def _to_os_path(path_like: str | Path) -> str:
    p = Path(path_like).expanduser()
    try:
        s = str(p.resolve(strict=False))
    except Exception:
        s = str(p)
    if os.name != "nt":
        return s
    if s.startswith("\\\\?\\"):
        return s
    if s.startswith("\\\\"):
        tail = s.lstrip("\\")
        return "\\\\?\\UNC\\" + tail
    return "\\\\?\\" + s


def _path_is_file(path_like: str | Path) -> bool:
    try:
        return bool(os.path.isfile(_to_os_path(path_like)))
    except Exception:
        try:
            return Path(path_like).is_file()
        except Exception:
            return False


def _norm_source_key(path_like: str | Path) -> str:
    s = str(path_like or "").strip()
    if not s:
        return ""
    p = Path(s).expanduser()
    try:
        return str(p.resolve()).strip().lower()
    except Exception:
        return str(p).strip().lower()


def _iter_md_files(
    src: Path,
    *,
    glob: str = "*.md",
    exclude_dirs: set[str] | None = None,
    exclude_names: set[str] | None = None,
) -> list[Path]:
    ex_dirs = {str(x).strip().lower() for x in (exclude_dirs or set()) if str(x).strip()}
    ex_names = {str(x).strip().lower() for x in (exclude_names or set()) if str(x).strip()}
    if _path_is_file(src):
        return [src]

    pool: list[Path] = []
    for p in src.rglob(glob):
        if not _path_is_file(p):
            continue
        if is_excluded_source_path(str(p)):
            continue
        parts = [str(x).strip().lower() for x in p.parts]
        if any(part in ex_dirs for part in parts):
            continue
        pool.append(p)

    # Detect directories that already have a main .en.md file.
    has_en_in_dir: set[str] = set()
    for p in pool:
        n = p.name.lower()
        if n.endswith(".en.md"):
            has_en_in_dir.add(str(p.parent).strip().lower())

    out: list[Path] = []
    for p in pool:
        n = p.name.lower()
        if n in ex_names:
            # Keep output.md as a fallback only when this directory has no .en.md.
            if n == "output.md":
                dir_k = str(p.parent).strip().lower()
                if dir_k not in has_en_in_dir:
                    out.append(p)
            continue
        out.append(p)
    return sorted(out)


def _read_text_tail(path: Path, *, max_bytes: int = 1_500_000) -> str:
    os_p = _to_os_path(path)
    try:
        size = int(os.path.getsize(os_p))
    except Exception:
        size = 0
    try:
        if size <= 0:
            return ""
        if size <= int(max_bytes):
            with open(os_p, "rb") as f:
                raw = f.read()
            return raw.decode("utf-8", errors="ignore")
        with open(os_p, "rb") as f:
            f.seek(max(0, size - int(max_bytes)))
            raw = f.read(int(max_bytes))
        return raw.decode("utf-8", errors="ignore")
    except Exception:
        return ""


def _extract_author_year_reference_records_from_md(md_text: str) -> list[dict[str, Any]]:
    """Return internally addressable author-year bibliography entries.

    The source Markdown remains author-year styled.  The sequential number in
    each returned record is an internal citation-card identity, not text that
    should be written back into the paper.
    """

    md = (md_text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalize_headings(md).split("\n")
    ref_i = next(
        (
            index
            for index, line in enumerate(lines)
            if HEADING.match(str(line or "").strip())
        ),
        None,
    )
    if ref_i is None:
        return []

    current_page = 0
    for line in lines[: ref_i + 1]:
        marker = re.match(
            r"^<!--\s*kb_page:\s*(\d+)\s*-->$",
            str(line or "").strip(),
            flags=re.IGNORECASE,
        )
        if marker:
            current_page = int(marker.group(1))

    bounded_tail: list[tuple[int, str]] = []
    for index, line in enumerate(lines[ref_i + 1 :], start=ref_i + 1):
        stripped = str(line or "").strip()
        if stripped.startswith("![") or (re.match(r"^#{1,6}\s+\S+", stripped) and not _REF_HEAD_RE.match(stripped)):
            break
        bounded_tail.append((index, str(line or "")))
    if not bounded_tail or any(
        _REF_START_BRACKET_RE.match(line.strip()) or _REF_START_DOT_RE.match(line.strip()) for _, line in bounded_tail
    ):
        return []
    if complete := paragraph_records(bounded_tail, current_page):
        return complete

    from kb.converter.reference_markdown import _format_author_year_references_block

    initial_page = current_page
    formatted = _format_author_year_references_block(bounded_tail)
    records: list[dict[str, Any]] = []
    for item in formatted:
        text = str(item or "").strip()
        marker = re.match(
            r"^<!--\s*kb_page:\s*(\d+)\s*-->$",
            text,
            flags=re.IGNORECASE,
        )
        if marker:
            current_page = int(marker.group(1))
            continue
        if not text or not _YEAR_ANY_RE.search(text):
            continue
        records.append(
            {
                "reference_number": len(records) + 1,
                "reference_text": text,
                "reference_style": "author_year",
                "synthetic_reference_number": True,
                "source_page": int(current_page) if current_page > 0 else 0,
            }
        )
    if len(records) >= 2:
        return records

    def _looks_like_author_year_start(value: str) -> bool:
        year_match = re.search(r"\b(?:18|19|20)\d{2}[a-z]?\.", value)
        if year_match is None:
            return False
        prefix = value[: year_match.start()].strip(" .;,")
        if re.search(r"(?i)^(?:preprint|arxiv|corr|proceedings|journal)\b", prefix):
            return False
        name_tokens = re.findall(
            r"(?:^|[\s,])(?:[A-Z]\.|[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'\u2019-]{1,})",
            prefix,
        )
        return len(name_tokens) >= 2

    fallback: list[dict[str, Any]] = []
    current_parts: list[str] = []
    entry_page = initial_page
    current_page = initial_page

    def _flush_fallback() -> None:
        nonlocal current_parts
        entry = re.sub(r"\s+", " ", " ".join(current_parts)).strip()
        current_parts = []
        if not entry or not _YEAR_ANY_RE.search(entry):
            return
        fallback.append(
            {
                "reference_number": len(fallback) + 1,
                "reference_text": entry,
                "reference_style": "author_year",
                "synthetic_reference_number": True,
                "source_page": int(entry_page) if entry_page > 0 else 0,
            }
        )

    for _index, raw_line in bounded_tail:
        stripped = str(raw_line or "").strip()
        marker = re.match(
            r"^<!--\s*kb_page:\s*(\d+)\s*-->$",
            stripped,
            flags=re.IGNORECASE,
        )
        if marker:
            _flush_fallback()
            current_page = int(marker.group(1))
            continue
        if not stripped:
            _flush_fallback()
            continue
        if _looks_like_author_year_start(stripped):
            _flush_fallback()
            entry_page = current_page
            current_parts = [stripped]
        elif current_parts:
            current_parts.append(stripped)
    _flush_fallback()
    return fallback if len(fallback) >= 2 else []
