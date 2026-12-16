from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import TypedDict
import threading

from kb import runtime_state as RUNTIME
from kb.caption_mentions import narrative_mention
from kb.equation_images import printed_equation
from kb.render_computation_cache import memoize_render_computation


class SourceBlock(TypedDict, total=False):
    doc_id: str
    block_id: str
    anchor_id: str
    kind: str
    heading_path: str
    heading_level: int
    order_index: int
    page_start: int
    page_end: int
    line_start: int
    line_end: int
    text: str
    raw_text: str
    list_marker: str
    number: int
    figure_id: str
    figure_ident: str
    paper_figure_number: int
    figure_scope: str
    figure_key: str
    figure_role: str
    linked_figure_block_id: str
    asset_name: str
    asset_name_alias: str
    equation_tag: str
    conversion_fallback_kind: str
    caption_text: str


_MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*)$")
_MD_LIST_RE = re.compile(r"^\s*([-*+]|\d+[.)])\s+(.*)$")
_MD_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
_MD_TABLE_RE = re.compile(r"^\s*\|.*\|\s*$")
_MD_FENCE_RE = re.compile(r"^\s*(```+|~~~+)\s*")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_PAGE_MARKER_RE = re.compile(r"^\s*<!--\s*kb_page\s*:\s*(\d{1,5})\s*-->\s*$", re.IGNORECASE)
_EXPLICIT_TABLE_CAPTION = re.compile(r"(?i)^table\.?\s*#?\d+\s*[.:：]")
_TABLE_CAPTION_START_RE = re.compile(r"^\s*(?:table\.?\s*#?\s*)(\d{1,4})\b", re.IGNORECASE)
_BOX_START_RE = re.compile(r"^\s*<!--\s*box:start\s+id=(\d+)\s*-->\s*$", re.IGNORECASE)
_BOX_END_RE = re.compile(r"^\s*<!--\s*box:end(?:\s+id=(\d+))?\s*-->\s*$", re.IGNORECASE)
_BOX_TITLE_RE = re.compile(r"^\s*\*\*\[\s*Box\s+(\d+)\b[^\]]*\]\*\*\s*$", re.IGNORECASE)
_EQ_NUMBER_RE = re.compile(
    r"(?:\b(?:eq|equation|formula)\s*[#(]?\s*|[\(])(\d{1,4})(?:\s*[)])",
    re.IGNORECASE,
)
_EQ_TAG_RE = re.compile(r"\\tag\{\s*(\d{1,4})\s*\}", re.IGNORECASE)
_FIG_NUMBER_RE = re.compile(r"(?:\bfig(?:ure)?\.?\s*#?\s*S?\s*|图\s*|第\s*)(\d{1,4})(?:\s*张图)?", re.IGNORECASE)
_TABLE_NUMBER_RE = re.compile(r"(?:table\.?\s*#?\s*|表\s*|第\s*(?=\d+\s*张表))(\d{1,4})(?!\d)", re.IGNORECASE)
_ANCHOR_HEADING_TAIL_RE = re.compile(r"\s*/\s*(?:Figure|Table|Equation|图|表|公式)\s*\d+\s*$", re.IGNORECASE)
_INLINE_EQ_RE = re.compile(r"\$[^$]{1,280}\$")
_DISPLAY_EQ_RE = re.compile(r"\$\$[\s\S]{1,6000}\$\$")
_EQ_ENV_RE = re.compile(r"\\begin\{(?:equation|align|gather|multline|eqnarray)\*?\}", re.IGNORECASE)
_TEX_CMD_RE = re.compile(r"\\[a-zA-Z]{2,}")
_STRUCT_CITE_RE = re.compile(
    r"\[\[\s*CITE\s*:\s*[A-Za-z0-9_-]{4,24}\s*:\s*\d{1,4}\s*\]\]",
    re.IGNORECASE,
)
_STRUCT_CITE_SINGLE_RE = re.compile(
    r"(?<!\[)\[\s*CITE\s*:\s*[A-Za-z0-9_-]{4,24}(?:\s*:\s*\d{1,4})?\s*\](?!\])",
    re.IGNORECASE,
)
_SID_INLINE_RE = re.compile(r"\[\s*SID\s*:\s*[A-Za-z0-9_-]{4,24}\s*\]", re.IGNORECASE)
_LATIN_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]{1,}")


def _anchor_id(kind: str, index: int) -> str:
    prefix_map = {
        "heading": "hd",
        "paragraph": "p",
        "equation": "eq",
        "figure": "fg",
        "list_item": "li",
        "blockquote": "bq",
        "code": "cd",
        "table": "tb",
    }
    prefix = prefix_map.get(str(kind or "").strip().lower(), "b")
    return f"{prefix}_{int(max(1, index)):05d}"


@memoize_render_computation
def normalize_inline_markdown(input_text: str) -> str:
    text = str(input_text or "")
    if not text:
        return ""
    text = _STRUCT_CITE_RE.sub(" ", text)
    text = _STRUCT_CITE_SINGLE_RE.sub(" ", text)
    text = _SID_INLINE_RE.sub(" ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"~~([^~]+)~~", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@memoize_render_computation
def normalize_match_text(input_text: str) -> str:
    return normalize_inline_markdown(input_text).lower()


def tokenize_match_text(input_text: str) -> list[str]:
    src = normalize_match_text(input_text)
    if not src:
        return []
    out: list[str] = []
    out.extend(_LATIN_TOKEN_RE.findall(src))
    for seq in _CJK_SEQ_RE.findall(src):
        if len(seq) <= 2:
            out.append(seq)
            continue
        for idx in range(0, len(seq) - 1):
            out.append(seq[idx : idx + 2])
    return out


def has_equation_signal(text: str) -> bool:
    src = str(text or "")
    if not src:
        return False
    low = src.lower()
    if "$$" in src:
        return True
    if "\\begin{equation" in low or "\\[" in src:
        return True
    if _INLINE_EQ_RE.search(src):
        return True
    if _TEX_CMD_RE.search(src) and re.search(r"[=^_]", src):
        return True
    return False


def is_display_equation_block(text: str) -> bool:
    src = str(text or "").strip()
    if not src:
        return False
    low = src.lower()
    if _DISPLAY_EQ_RE.search(src):
        return True
    if _EQ_ENV_RE.search(src):
        return True
    if "\\[" in src and "\\]" in src:
        return True

    if src.endswith(")") and " (" in src:
        from .converter.measured_displays import estimate_tag

        if estimate_tag(src):
            return True

    # Inline formulas do not turn their surrounding quantifier into a display.
    prose = re.sub(r"(?<!\$)\$(?!\$)[^$]+\$(?!\$)", " ", src)
    if prose != src and len(re.findall(r"\b[A-Za-z]{3,}\b", prose)) >= 2:
        return False

    # Fallback: allow concise single-line formula-like blocks.
    if not has_equation_signal(src):
        return False
    non_empty_lines = [line for line in src.splitlines() if str(line).strip()]
    if len(non_empty_lines) > 2:
        return False

    formula_marker = bool(
        ("=" in src)
        or ("\\tag{" in low)
        or ("\\sum" in src)
        or ("\\int" in src)
        or ("\\frac" in src)
        or ("\\mathcal" in src)
        or ("\\mathbf" in src)
    )
    if not formula_marker:
        return False

    clean = normalize_inline_markdown(src)
    if not clean:
        return False
    latin_words = re.findall(r"[A-Za-z]{3,}", clean)
    cjk_words = re.findall(r"[\u4e00-\u9fff]{2,}", clean)
    # Too many natural-language words usually means paragraph with inline math.
    return (len(latin_words) + len(cjk_words)) <= 12


def extract_equation_number(text: str) -> int:
    src = str(text or "")
    if not src:
        return 0
    if " (" in src:
        from .converter.measured_displays import estimate_tag

        if tag := estimate_tag(src.strip()):
            return int(tag) if tag.isdecimal() else 0
    m_tag = _EQ_TAG_RE.search(src)
    if m_tag:
        try:
            number = int(str(m_tag.group(1) or "0"))
        except Exception:
            number = 0
        if number > 0:
            return number
    m = _EQ_NUMBER_RE.search(src)
    if not m:
        return 0
    try:
        number = int(str(m.group(1) or "0"))
    except Exception:
        return 0
    return number if number > 0 else 0


def extract_figure_number(text: str) -> int:
    src = str(text or "")
    if not src:
        return 0
    m = _FIG_NUMBER_RE.search(src)
    if not m:
        return 0
    try:
        number = int(str(m.group(1) or "0"))
    except Exception:
        return 0
    return number if number > 0 else 0


def extract_figure_identity(text: str) -> dict[str, object]:
    """Extract a stable figure scope/key from an explicit caption or image alt."""
    src = normalize_inline_markdown(text)
    if not src or narrative_mention(src):
        return {}
    patterns = (
        ("extended_data", re.compile(r"^Extended\s+Data\s+Fig(?:ure)?\.?\s*(\d{1,4})\b", re.IGNORECASE)),
        ("supplementary", re.compile(r"^(?:Supplementary|Supplemental)\s+Fig(?:ure)?\.?\s*S?\s*(\d{1,4})\b", re.IGNORECASE)),
        ("supplementary", re.compile(r"^Fig(?:ure)?(?:[.\s]+S\s*|(?-i:S))([0-9]{1,4})\b", re.IGNORECASE)),
        ("main", re.compile(r"^Fig(?:ure)?\.?\s*#?\s*(\d{1,4})\b", re.IGNORECASE)),
    )
    for scope, pattern in patterns:
        match = pattern.search(src)
        if not match:
            continue
        try:
            number = int(match.group(1) or 0)
        except Exception:
            number = 0
        if number <= 0:
            continue
        return {
            "paper_figure_number": number,
            "figure_scope": scope,
            "figure_key": f"{scope}:{number}",
        }
    return {}


def _figure_heading_label(number: int, scope: str = "") -> str:
    if str(scope or "").strip().lower() == "extended_data":
        return f"Extended Data Figure {int(number)}"
    if str(scope or "").strip().lower() == "supplementary":
        return f"Supplementary Figure {int(number)}"
    return f"Figure {int(number)}"


def _extract_panel_marker_letters(text: str) -> list[str]:
    src = normalize_inline_markdown(text)
    if not src:
        return []
    letters: list[str] = []
    for match in re.finditer(r"\(\s*([A-Za-z])\s*\)", src):
        letter = str(match.group(1) or "").strip().lower()
        if letter:
            letters.append(letter)
    for match in re.finditer(r"(?<![A-Za-z0-9])([A-Ga-g])\s+(?=[A-Z])", src):
        letter = str(match.group(1) or "").strip().lower()
        if letter:
            letters.append(letter)
    return letters


def _looks_like_figure_panel_continuation(text: str) -> bool:
    src = re.sub(r"\s+", " ", normalize_inline_markdown(text)).strip()
    if len(src) < 16:
        return False
    if re.match(r"^(?:\(?\s*[A-Ga-g]\s*\)?|\*\*\s*[A-Ga-g]\s*\*\*)\s+(?=[A-Z])", src):
        return True
    letters = [letter for letter in _extract_panel_marker_letters(src) if "a" <= letter <= "g"]
    return len(set(letters)) >= 2


def _formula_tokens(text: str) -> list[str]:
    src = str(text or "")
    if not src:
        return []
    out: list[str] = []
    out.extend(x.lower() for x in (_TEX_CMD_RE.findall(src) or []))
    out.extend(x.lower() for x in (re.findall(r"[A-Za-z](?:_[A-Za-z0-9]+)?(?:\^[A-Za-z0-9]+)?", src) or []))
    out.extend(re.findall(r"\b\d{1,4}\b", src) or [])
    return out


def _token_overlap_score(a: str, b: str) -> float:
    ta = set(tokenize_match_text(a))
    tb = set(tokenize_match_text(b))
    if not ta or not tb:
        return 0.0
    overlap = sum(1 for token in ta if token in tb)
    return overlap / math.sqrt(max(1, len(ta)) * max(1, len(tb)))


def _formula_overlap_score(a: str, b: str) -> float:
    ta = set(_formula_tokens(a))
    tb = set(_formula_tokens(b))
    if not ta or not tb:
        return 0.0
    overlap = sum(1 for token in ta if token in tb)
    return overlap / math.sqrt(max(1, len(ta)) * max(1, len(tb)))


def _heading_overlap_score(needle: str, heading: str) -> float:
    n = normalize_match_text(needle)
    h = normalize_match_text(heading)
    if not n or not h:
        return 0.0
    score = 0.0
    if h in n or n in h:
        score += 0.65
    score += _token_overlap_score(n, h)
    return score


def _equation_number_score(block: SourceBlock, target_number: int) -> float:
    if int(target_number or 0) <= 0:
        return 0.0
    try:
        block_number = int(block.get("number") or 0)
    except Exception:
        block_number = 0
    if block_number > 0 and block_number == int(target_number):
        return 1.15
    text = normalize_match_text(str(block.get("text") or ""))
    if not text:
        return 0.0
    if re.search(rf"\(\s*{int(target_number)}\s*\)", text):
        return 1.0
    if re.search(rf"\beq(?:uation)?\s*\.?\s*{int(target_number)}\b", text, flags=re.IGNORECASE):
        return 0.95
    return 0.0


def _figure_number_score(block: SourceBlock, target_number: int) -> float:
    if int(target_number or 0) <= 0:
        return 0.0
    text = normalize_match_text(str(block.get("text") or block.get("raw_text") or ""))
    if not text:
        return 0.0
    try:
        block_number = int(block.get("paper_figure_number") or block.get("number") or 0)
    except Exception:
        block_number = 0
    if block_number > 0 and block_number == int(target_number):
        score = 1.08
        if str(block.get("figure_role") or "").strip().lower() == "caption":
            score += 0.12
        return score
    if re.search(rf"\bfig(?:ure)?\.?\s*#?\s*{int(target_number)}\b", text, flags=re.IGNORECASE):
        return 0.96
    return 0.0


def doc_id_for_path(md_path: Path | str) -> str:
    raw = str(md_path or "").strip().replace("\\", "/").lower()
    return hashlib.sha1(raw.encode("utf-8", "ignore")).hexdigest()[:12]


def _join_heading_path(base: str, tail: str) -> str:
    base_clean = str(base or "").strip().strip("/")
    tail_clean = str(tail or "").strip().strip("/")
    if base_clean and tail_clean:
        return f"{base_clean} / {tail_clean}"
    return base_clean or tail_clean


def _load_figure_identity_by_asset(md_path: Path | str) -> dict[str, dict]:
    path = Path(str(md_path or "")).expanduser()
    assets_dir = path.parent / "assets"
    if not assets_dir.exists():
        return {}

    figure_index_path = assets_dir / "figure_index.json"
    rows: list[dict] = []
    if figure_index_path.exists():
        try:
            payload = json.loads(figure_index_path.read_text(encoding="utf-8"))
            figures = payload.get("figures") if isinstance(payload, dict) else None
            if isinstance(figures, list):
                rows = [dict(item) for item in figures if isinstance(item, dict)]
        except Exception:
            rows = []

    if not rows:
        for meta_path in sorted(assets_dir.glob("page_*_fig_index.json")):
            try:
                payload = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            figures = payload.get("figures") if isinstance(payload, dict) else None
            if not isinstance(figures, list):
                continue
            rows.extend(dict(item) for item in figures if isinstance(item, dict))

    out: dict[str, dict] = {}
    for row in rows:
        raw_name = str(row.get("asset_name_raw") or row.get("asset_name") or "").strip()
        alias_name = str(row.get("asset_name_alias") or "").strip()
        if raw_name:
            out[raw_name] = dict(row)
        if alias_name:
            out[alias_name] = dict(row)
    return out


def _bind_table_captions_monotonically(blocks: list[SourceBlock]) -> None:
    """Bind authored table captions to grids once, in local document order."""
    tables = sorted(
        (block for block in blocks if str(block.get("kind") or "").strip().lower() == "table"),
        key=lambda block: int(block.get("line_start") or 0),
    )
    captions: list[dict[str, object]] = []
    for block in blocks:
        if str(block.get("kind") or "").strip().lower() != "paragraph":
            continue
        raw_text = str(block.get("raw_text") or block.get("text") or "")
        raw_lines = raw_text.splitlines() or [raw_text]
        matched_lines: list[tuple[int, re.Match[str], str]] = []
        for offset, raw_line in enumerate(raw_lines):
            line_text = normalize_inline_markdown(raw_line)
            match = _TABLE_CAPTION_START_RE.match(line_text)
            if match and not narrative_mention(line_text):
                matched_lines.append((offset, match, line_text))
        if not matched_lines:
            continue
        full_caption_text = normalize_inline_markdown(raw_text)
        for offset, match, line_text in matched_lines:
            captions.append(
                {
                    "line": int(block.get("line_start") or 0) + int(offset),
                    "page": int(block.get("page_start") or 0),
                    "number": int(match.group(1)),
                    "text": (full_caption_text if len(matched_lines) == 1 else line_text)[:1200],
                }
            )
    if not tables or not captions:
        return

    events: list[tuple[int, int, str, object]] = []
    events.extend((int(item["line"]), 0, "caption", item) for item in captions)
    events.extend((int(table.get("line_start") or 0), 1, "table", table) for table in tables)
    events.sort(key=lambda item: (item[0], item[1]))

    pending: list[dict[str, object]] = []
    bound_pages: dict[str, int] = {}
    last_table: SourceBlock | None = None

    def bind(table: SourceBlock, caption: dict[str, object]) -> None:
        number = int(caption.get("number") or 0)
        if number <= 0:
            return
        table["number"] = number
        table["table_number"] = number
        table["caption_text"] = str(caption.get("text") or "").strip()[:1200]
        bound_pages[str(table.get("block_id") or id(table))] = int(caption.get("page") or 0)

    for line_no, _order, event_kind, payload in events:
        if event_kind == "caption":
            caption = payload if isinstance(payload, dict) else {}
            last_id = str((last_table or {}).get("block_id") or (id(last_table) if last_table else ""))
            gap = int(line_no - int((last_table or {}).get("line_end") or 0)) if last_table else 10_000
            last_page = int((last_table or {}).get("page_start") or 0)
            cap_page = int(caption.get("page") or 0)
            same_page = last_page <= 0 or cap_page <= 0 or last_page == cap_page
            if last_table is not None and 0 <= gap <= 4 and same_page:
                # Earlier conversions may have formatted a distant prose
                # reference like a caption. Require an explicit, same-number
                # caption on the table page. Keep adjacent-page continuations.
                old_page = bound_pages.get(last_id, 0)
                local = (last_page == cap_page and 0 < old_page < cap_page - 1
                         and caption.get("number") == last_table.get("number")
                         and _EXPLICIT_TABLE_CAPTION.match(str(caption.get("text") or "")))
                if last_id not in bound_pages or local:
                    bind(last_table, caption)
                    continue
            pending.append(caption)
            continue

        table = payload if isinstance(payload, dict) else None
        if table is None:
            continue
        pending = [
            caption
            for caption in pending
            if 0 <= int(line_no - int(caption.get("line") or 0)) <= 80
        ]
        # A previous page may have an unparsed table. Its caption can
        # survive the line window when footers disappear. Prefer an
        # explicit local label even across long multi-paragraph notes,
        # but keep a run of consecutive captions spanning the break.
        page = int(table.get("page_start") or 0)
        if pending and 0 < int(pending[0]["page"]) < page:
            start = next((i for i, cap in enumerate(pending) if cap["page"] == page), None)
            if (start and int(pending[start]["line"]) - int(pending[start - 1]["line"]) > 4
                    and _EXPLICIT_TABLE_CAPTION.match(str(pending[start]["text"]))):
                pending = pending[start:]
        # A sentence such as "Table 2 summarizes ..." may be dozens of
        # lines before a real Table 4 caption. Keep consecutive captions
        # together but do not let an older mention take their grid.
        if pending and line_no - int(pending[-1]["line"]) <= 4:
            start = len(pending) - 1
            while start and int(pending[start]["line"]) - int(pending[start - 1]["line"]) <= 4:
                start -= 1
            if _EXPLICIT_TABLE_CAPTION.match(str(pending[start]["text"])):
                pending = pending[start:]
        if pending:
            bind(table, pending.pop(0))
        last_table = table


def build_source_blocks(
    md_text: str,
    *,
    doc_id: str,
    figure_meta_by_asset: dict[str, dict] | None = None,
) -> list[SourceBlock]:
    lines = str(md_text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if not lines:
        return []

    blocks: list[SourceBlock] = []
    counters: dict[str, int] = {}
    heading_stack: list[tuple[int, str]] = []
    para_buf: list[str] = []
    para_start = 0
    table_buf: list[str] = []
    table_start = 0
    code_buf: list[str] = []
    code_start = 0
    in_fence = False
    fence_mark = ""
    order_index = 0
    current_page = 0
    box_stack: list[dict[str, object]] = []
    pending_figure_context: dict[str, object] | None = None
    caption_follow_context: dict[str, object] | None = None

    def heading_path() -> str:
        base = " / ".join(item[1] for item in heading_stack if item[1]).strip()
        box_label = str((box_stack[-1] or {}).get("label") or "").strip() if box_stack else ""
        return _join_heading_path(base, box_label)

    def push(
        kind: str,
        raw_text: str,
        *,
        line_start: int,
        line_end: int,
        number: int = 0,
        extras: dict[str, object] | None = None,
    ) -> SourceBlock | None:
        nonlocal order_index
        clean = normalize_inline_markdown(raw_text)
        if kind not in {"heading", "figure"} and len(clean) < 4:
            return None
        counters[kind] = int(counters.get(kind, 0) or 0) + 1
        order_index += 1
        block: SourceBlock = {
            "doc_id": doc_id,
            "block_id": f"blk_{doc_id}_{order_index:05d}",
            "anchor_id": _anchor_id(kind, counters[kind]),
            "kind": kind,
            "heading_path": heading_path(),
            "order_index": order_index,
            "line_start": int(max(1, line_start)),
            "line_end": int(max(line_start, line_end)),
            "text": clean[:4000],
            "raw_text": str(raw_text or "")[:12000],
        }
        if current_page > 0:
            block["page_start"] = int(current_page)
            block["page_end"] = int(current_page)
        if int(number or 0) > 0:
            block["number"] = int(number)
            if kind == "figure":
                block["paper_figure_number"] = int(number)
        if extras:
            for key, value in extras.items():
                if value is None:
                    continue
                if isinstance(value, str) and not value.strip():
                    continue
                block[key] = value
        blocks.append(block)
        return block

    def flush_paragraph(end_line: int) -> None:
        nonlocal para_buf, para_start, pending_figure_context, caption_follow_context
        if not para_buf:
            return
        raw = "\n".join(para_buf).strip()
        para_buf = []
        if not raw:
            return
        is_table_caption = any(
            _TABLE_CAPTION_START_RE.match(normalize_inline_markdown(raw_line))
            for raw_line in raw.splitlines()
        )
        is_equation = is_display_equation_block(raw) and not is_table_caption
        extras: dict[str, object] | None = None
        next_caption_follow_context: dict[str, object] | None = None
        if pending_figure_context:
            pending_number = int(pending_figure_context.get("paper_figure_number") or pending_figure_context.get("number") or 0)
            caption_identity = extract_figure_identity(raw)
            # Only a label can introduce a caption. A plot label on the
            # preceding line can share a paragraph with a marked caption.
            if not caption_identity and pending_number and "\n" in raw:
                labels = [line for line in raw.splitlines()[1:] if line.lstrip().startswith("**")]
                if len(labels) == 1:
                    caption_identity = extract_figure_identity(labels[0])
            caption_number = int(caption_identity.get("paper_figure_number") or 0)
            if not caption_number and re.match(
                r"^(?:图|第\s*\d+\s*张图|fig(?:ure)?\.?\s*\d{1,4}[a-z][.:|])",
                normalize_inline_markdown(raw), re.I,
            ):
                caption_number = extract_figure_number(raw)
            effective_number = pending_number if pending_number > 0 else caption_number
            if effective_number > 0 and (pending_number <= 0 or caption_number == pending_number):
                linked_figure_block_id = str(pending_figure_context.get("figure_block_id") or "").strip()
                figure_scope = str(
                    caption_identity.get("figure_scope")
                    or pending_figure_context.get("figure_scope")
                    or "main"
                ).strip().lower()
                figure_key = str(caption_identity.get("figure_key") or f"{figure_scope}:{effective_number}").strip()
                figure_heading = _join_heading_path(
                    heading_path(),
                    _figure_heading_label(effective_number, figure_scope),
                )
                if linked_figure_block_id:
                    for block in reversed(blocks):
                        if str(block.get("block_id") or "").strip() != linked_figure_block_id:
                            continue
                        block["number"] = int(effective_number)
                        block["paper_figure_number"] = int(effective_number)
                        block["figure_scope"] = figure_scope
                        block["figure_key"] = figure_key
                        if str(block.get("text") or "").strip().lower() in {"figure", "fig", "fig."}:
                            block["text"] = _figure_heading_label(effective_number, figure_scope)
                        if str(block.get("raw_text") or "").strip().lower() in {"figure", "fig", "fig."}:
                            block["raw_text"] = _figure_heading_label(effective_number, figure_scope)
                        block["heading_path"] = figure_heading or heading_path()
                        if not str(block.get("caption_text") or "").strip():
                            block["caption_text"] = normalize_inline_markdown(raw)[:1200]
                        break
                extras = {
                    "figure_id": str(pending_figure_context.get("figure_id") or "").strip(),
                    "figure_ident": str(pending_figure_context.get("figure_ident") or "").strip(),
                    "paper_figure_number": effective_number,
                    "figure_scope": figure_scope,
                    "figure_key": figure_key,
                    "figure_role": "caption",
                    "linked_figure_block_id": linked_figure_block_id,
                    "asset_name": str(pending_figure_context.get("asset_name") or "").strip(),
                    "asset_name_alias": str(pending_figure_context.get("asset_name_alias") or "").strip(),
                    "caption_text": normalize_inline_markdown(raw)[:1200],
                    "heading_path": figure_heading or heading_path(),
                }
                next_caption_follow_context = {
                    "figure_block_id": linked_figure_block_id,
                    "figure_id": str(pending_figure_context.get("figure_id") or "").strip(),
                    "figure_ident": str(pending_figure_context.get("figure_ident") or "").strip(),
                    "paper_figure_number": effective_number,
                    "figure_scope": figure_scope,
                    "figure_key": figure_key,
                    "asset_name": str(pending_figure_context.get("asset_name") or "").strip(),
                    "asset_name_alias": str(pending_figure_context.get("asset_name_alias") or "").strip(),
                    "heading_path": figure_heading or heading_path(),
                    "remaining": 2,
                }
            elif not pending_number and re.match(
                r"(?i)^fig(?:ure)?\.?\s+[a-z]\.\s*\d{1,3}[.:|]", normalize_inline_markdown(raw),
            ):
                # Appendix labels such as A.1 may refer to a numeric figure in
                # the body. Preserve the local caption without borrowing its number.
                extras = {
                    "linked_figure_block_id": pending_figure_context.get("figure_block_id"),
                    "figure_role": "caption",
                    "caption_text": normalize_inline_markdown(raw)[:1200],
                    "asset_name": pending_figure_context.get("asset_name"),
                }
            pending_figure_context = None
        elif caption_follow_context and _looks_like_figure_panel_continuation(raw):
            try:
                follow_number = int(caption_follow_context.get("paper_figure_number") or 0)
            except Exception:
                follow_number = 0
            extras = {
                "figure_id": str(caption_follow_context.get("figure_id") or "").strip(),
                "figure_ident": str(caption_follow_context.get("figure_ident") or "").strip(),
                "paper_figure_number": follow_number if follow_number > 0 else None,
                "figure_scope": str(caption_follow_context.get("figure_scope") or "").strip(),
                "figure_key": str(caption_follow_context.get("figure_key") or "").strip(),
                "figure_role": "caption_continuation",
                "linked_figure_block_id": str(caption_follow_context.get("figure_block_id") or "").strip(),
                "asset_name": str(caption_follow_context.get("asset_name") or "").strip(),
                "asset_name_alias": str(caption_follow_context.get("asset_name_alias") or "").strip(),
                "caption_text": normalize_inline_markdown(raw)[:1200],
                "heading_path": str(caption_follow_context.get("heading_path") or heading_path()).strip() or heading_path(),
            }
            remaining = 0
            try:
                remaining = int(caption_follow_context.get("remaining") or 0)
            except Exception:
                remaining = 0
            if remaining > 1:
                next_caption_follow_context = dict(caption_follow_context)
                next_caption_follow_context["remaining"] = remaining - 1
        else:
            caption_follow_context = None
        if is_equation and " (" in raw:
            from .converter.measured_displays import estimate_tag

            if tag := estimate_tag(raw):
                extras = {**(extras or {}), "equation_tag": tag}
        push(
            "equation" if is_equation else "paragraph",
            raw,
            line_start=para_start,
            line_end=end_line,
            number=(extract_equation_number(raw) if is_equation else 0),
            extras=extras,
        )
        caption_follow_context = next_caption_follow_context

    def flush_table(end_line: int) -> None:
        nonlocal table_buf, table_start
        if not table_buf:
            return
        raw = "\n".join(table_buf).strip()
        table_buf = []
        if raw:
            table_number = 0
            caption = ""
            # Only an adjacent label can name the table. A cell may refer
            # to an entirely different table in the same paper. Converted
            # Markdown commonly leaves one blank line between a caption and the
            # table, so inspecting only the immediately preceding line loses the
            # authoritative table number.
            candidates: list[str] = []
            try:
                previous: list[str] = []
                for before in range(table_start - 2, max(-1, table_start - 6), -1):
                    if before < 0 or before >= len(lines):
                        continue
                    prev = str(lines[before]).strip()
                    if not prev:
                        continue
                    if _MD_TABLE_RE.match(prev) or _MD_HEADING_RE.match(prev) or _PAGE_MARKER_RE.match(prev):
                        break
                    previous.append(prev)
                    if len(previous) >= 2:
                        break
                for prev in reversed(previous):
                    candidates.insert(0, prev)
            except Exception:
                pass
            try:
                for ahead in range(end_line, min(end_line + 4, len(lines))):
                    candidate = str(lines[ahead] if ahead < len(lines) else "").strip()
                    if not candidate:
                        continue
                    if _MD_TABLE_RE.match(candidate) or _MD_HEADING_RE.match(candidate) or _PAGE_MARKER_RE.match(candidate):
                        break
                    candidates.append(candidate)
            except Exception:
                pass
            for candidate in candidates:
                label = normalize_inline_markdown(candidate)
                m = _TABLE_NUMBER_RE.match(label)
                if m and not narrative_mention(label):
                    try:
                        table_number = int(m.group(1))
                    except Exception:
                        table_number = 0
                    if not caption:
                        caption = candidate.strip()[:300]
                    if table_number > 0:
                        break
            extras = {}
            if table_number > 0:
                extras["table_number"] = table_number
                extras["caption_text"] = normalize_inline_markdown(caption or raw[:300])
            push("table", raw, line_start=table_start, line_end=end_line, number=table_number, extras=extras or None)

    def flush_code(end_line: int) -> None:
        nonlocal code_buf, code_start
        if not code_buf:
            return
        raw = "\n".join(code_buf).strip()
        code_buf = []
        if raw:
            push("code", raw, line_start=code_start, line_end=end_line)

    for line_no, raw in enumerate(lines, start=1):
        line = str(raw or "")
        fence = _MD_FENCE_RE.match(line)
        if in_fence:
            if fence and str(fence.group(1) or "").startswith(fence_mark):
                flush_code(line_no)
                in_fence = False
                fence_mark = ""
                continue
            code_buf.append(line)
            continue
        if fence:
            flush_paragraph(max(1, line_no - 1))
            flush_table(max(1, line_no - 1))
            in_fence = True
            fence_mark = str(fence.group(1) or "")[:3]
            code_buf = []
            code_start = line_no + 1
            continue

        page_marker = _PAGE_MARKER_RE.match(line)
        if page_marker:
            flush_paragraph(max(1, line_no - 1))
            flush_table(max(1, line_no - 1))
            pending_figure_context = None
            caption_follow_context = None
            try:
                current_page = int(str(page_marker.group(1) or "0"))
            except Exception:
                current_page = 0
            continue

        heading = _MD_HEADING_RE.match(line)
        if heading:
            flush_paragraph(max(1, line_no - 1))
            flush_table(max(1, line_no - 1))
            pending_figure_context = None
            caption_follow_context = None
            level = len(str(heading.group(1) or ""))
            text = normalize_inline_markdown(str(heading.group(2) or ""))
            if text:
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, text))
                push("heading", text, line_start=line_no, line_end=line_no, extras={"heading_level": level})
            continue

        box_start = _BOX_START_RE.match(line)
        if box_start:
            flush_paragraph(max(1, line_no - 1))
            flush_table(max(1, line_no - 1))
            pending_figure_context = None
            caption_follow_context = None
            try:
                box_id = int(str(box_start.group(1) or "0"))
            except Exception:
                box_id = 0
            if box_id > 0:
                box_stack.append({"id": box_id, "label": f"Box {box_id}"})
            continue

        box_end = _BOX_END_RE.match(line)
        if box_end:
            flush_paragraph(max(1, line_no - 1))
            flush_table(max(1, line_no - 1))
            pending_figure_context = None
            caption_follow_context = None
            end_id = 0
            try:
                end_id = int(str(box_end.group(1) or "0"))
            except Exception:
                end_id = 0
            if box_stack:
                if end_id > 0:
                    for idx in range(len(box_stack) - 1, -1, -1):
                        try:
                            current_id = int(box_stack[idx].get("id") or 0)
                        except Exception:
                            current_id = 0
                        if current_id == end_id:
                            del box_stack[idx:]
                            break
                    else:
                        box_stack.pop()
                else:
                    box_stack.pop()
            continue

        if _MD_TABLE_RE.match(line):
            flush_paragraph(max(1, line_no - 1))
            pending_figure_context = None
            caption_follow_context = None
            if not table_buf:
                table_start = line_no
            table_buf.append(line)
            continue
        flush_table(max(1, line_no - 1))

        image_match = _MD_IMAGE_RE.search(line)
        if image_match:
            flush_paragraph(max(1, line_no - 1))
            caption_follow_context = None
            if printed := printed_equation(line, current_page):
                pending_figure_context = None
                push("equation", printed.locator(), line_start=line_no, line_end=line_no,
                     number=printed.number, extras={"asset_name": printed.asset, "equation_tag": printed.tag,
                                                     "conversion_fallback_kind": "equation_image"})
                continue
            alt_text = str(image_match.group(1) or "").strip()
            raw_path = str(image_match.group(2) or "").strip().strip('"').strip("'")
            asset_name = Path(raw_path).name
            meta = dict((figure_meta_by_asset or {}).get(asset_name) or {})
            caption_before_block: SourceBlock | None = None
            caption_before_identity: dict[str, object] = {}
            if blocks:
                candidate = blocks[-1]
                candidate_page = int(candidate.get("page_start") or 0)
                candidate_line_end = int(candidate.get("line_end") or 0)
                candidate_identity = extract_figure_identity(
                    str(candidate.get("raw_text") or candidate.get("text") or "")
                )
                if (
                    str(candidate.get("kind") or "").strip().lower() == "paragraph"
                    and candidate_page == int(current_page or 0)
                    and candidate_line_end >= max(1, line_no - 3)
                    and candidate_identity
                ):
                    caption_before_block = candidate
                    caption_before_identity = candidate_identity
            alt_identity = extract_figure_identity(alt_text or line)
            meta_number = 0
            try:
                meta_number = int(meta.get("paper_figure_number") or meta.get("fig_no") or 0)
            except Exception:
                meta_number = 0
            caption_before_number = int(caption_before_identity.get("paper_figure_number") or 0)
            alt_number = int(alt_identity.get("paper_figure_number") or extract_figure_number(alt_text or line) or 0)
            if meta_number > 0 and caption_before_number > 0 and meta_number != caption_before_number:
                caption_before_block = None
                caption_before_identity = {}
                caption_before_number = 0
            figure_number = meta_number or caption_before_number or alt_number
            figure_scope = str(
                meta.get("figure_scope")
                or caption_before_identity.get("figure_scope")
                or alt_identity.get("figure_scope")
                or ("main" if figure_number > 0 else "")
            ).strip().lower()
            figure_key = str(
                meta.get("figure_key")
                or (f"{figure_scope}:{figure_number}" if figure_scope and figure_number > 0 else "")
            ).strip()
            generic_alt = bool(re.fullmatch(r"fig(?:ure)?\.?", alt_text, flags=re.IGNORECASE))
            figure_text = alt_text or str(line or "").strip()
            if (not alt_text or generic_alt or figure_scope != "main") and figure_number > 0:
                figure_text = _figure_heading_label(figure_number, figure_scope)
            if figure_text:
                figure_heading = (
                    _join_heading_path(heading_path(), _figure_heading_label(figure_number, figure_scope))
                    if figure_number > 0
                    else ""
                )
                figure_block = push(
                    "figure",
                    figure_text,
                    line_start=line_no,
                    line_end=line_no,
                    number=figure_number,
                    extras={
                        "figure_id": str(meta.get("figure_id") or "").strip(),
                        "figure_ident": str(meta.get("figure_ident") or meta.get("fig_ident") or "").strip(),
                        "paper_figure_number": figure_number if figure_number > 0 else None,
                        "figure_scope": figure_scope,
                        "figure_key": figure_key,
                        "asset_name": asset_name,
                        "asset_name_alias": str(meta.get("asset_name_alias") or "").strip(),
                        "caption_text": str(meta.get("caption") or "").strip(),
                        "heading_path": figure_heading or heading_path(),
                    },
                )
                figure_block_id = str((figure_block or {}).get("block_id") or "").strip()
                if caption_before_block is not None:
                    caption_before_block["number"] = int(figure_number)
                    caption_before_block["paper_figure_number"] = int(figure_number)
                    caption_before_block["figure_scope"] = figure_scope
                    caption_before_block["figure_key"] = figure_key
                    caption_before_block["figure_role"] = "caption"
                    caption_before_block["linked_figure_block_id"] = figure_block_id
                    caption_before_block["asset_name"] = asset_name
                    caption_before_block["asset_name_alias"] = str(meta.get("asset_name_alias") or "").strip()
                    caption_before_block["caption_text"] = normalize_inline_markdown(
                        str(caption_before_block.get("raw_text") or caption_before_block.get("text") or "")
                    )[:1200]
                    caption_before_block["heading_path"] = figure_heading or heading_path()
                    if figure_block is not None:
                        figure_block["caption_text"] = str(caption_before_block.get("caption_text") or "")
                    pending_figure_context = None
                else:
                    pending_figure_context = {
                        "figure_block_id": figure_block_id,
                        "figure_id": str(meta.get("figure_id") or "").strip(),
                        "figure_ident": str(meta.get("figure_ident") or meta.get("fig_ident") or "").strip(),
                        "paper_figure_number": figure_number,
                        "figure_scope": figure_scope,
                        "figure_key": figure_key,
                        "asset_name": asset_name,
                        "asset_name_alias": str(meta.get("asset_name_alias") or "").strip(),
                    }
            continue

        if not line.strip():
            flush_paragraph(max(1, line_no - 1))
            continue

        box_title = _BOX_TITLE_RE.match(line)
        if box_title and box_stack:
            try:
                title_box_id = int(str(box_title.group(1) or "0"))
            except Exception:
                title_box_id = 0
            if title_box_id > 0:
                box_stack[-1]["label"] = f"Box {title_box_id}"

        list_match = _MD_LIST_RE.match(line)
        if list_match:
            flush_paragraph(max(1, line_no - 1))
            pending_figure_context = None
            push(
                "list_item",
                str(list_match.group(2) or ""),
                line_start=line_no,
                line_end=line_no,
                extras={"list_marker": str(list_match.group(1) or "").strip()},
            )
            continue

        quote_match = _MD_BLOCKQUOTE_RE.match(line)
        if quote_match:
            flush_paragraph(max(1, line_no - 1))
            pending_figure_context = None
            push("blockquote", str(quote_match.group(1) or ""), line_start=line_no, line_end=line_no)
            continue

        if not para_buf:
            para_start = line_no
        para_buf.append(line)

    flush_table(len(lines))
    flush_paragraph(len(lines))
    if in_fence:
        flush_code(len(lines))
    _bind_table_captions_monotonically(blocks)
    return blocks


def build_anchor_index(blocks: list[SourceBlock]) -> dict[str, list[dict]]:
    """Build a pre-indexed anchor lookup from SourceBlocks.

    Returns a dict keyed by anchor kind ("figures", "tables", "equations"),
    each containing a list of entries with number, caption, block_id, heading_path.

    Caption blocks (paragraphs with figure_role="caption") are merged into the
    figure entry with the same paper_figure_number so the full caption text is
    available without scanning paragraphs at query time.
    """
    index: dict[str, list[dict]] = {"figures": [], "tables": [], "equations": []}
    seen_texts: dict[str, set[str]] = {"figures": set(), "tables": set(), "equations": set()}

    # First pass: collect figure-anchor blocks and caption blocks separately.
    figure_entries: dict[str, dict] = {}
    caption_blocks: list[SourceBlock] = []

    for block in blocks or []:
        kind = str(block.get("kind") or "").strip().lower()
        if kind == "figure":
            number = int(block.get("paper_figure_number") or block.get("number") or 0)
            if number <= 0:
                continue
            figure_scope = str(block.get("figure_scope") or "main").strip().lower() or "main"
            figure_key = str(block.get("figure_key") or f"{figure_scope}:{number}").strip()
            caption = str(block.get("caption_text") or block.get("text") or "").strip()
            parent_heading = _ANCHOR_HEADING_TAIL_RE.sub("", str(block.get("heading_path") or "").strip()).strip()
            entry = {
                "number": number,
                "figure_scope": figure_scope,
                "figure_key": figure_key,
                "caption_text": caption,
                "block_id": str(block.get("block_id") or "").strip(),
                "heading_path": parent_heading or str(block.get("heading_path") or "").strip(),
                "line_start": int(block.get("line_start") or 0),
                "line_end": int(block.get("line_end") or 0),
                "kind": "figure",
            }
            if figure_key not in figure_entries:
                figure_entries[figure_key] = entry
        elif kind == "table":
            number = int(block.get("number") or 0)
            if number <= 0:
                continue
            caption = str(block.get("caption_text") or "").strip()
            if not caption:
                caption = str(block.get("text") or "").strip()[:200]
            dedup_key = f"{number}|{caption}"
            if dedup_key in seen_texts["tables"]:
                continue
            seen_texts["tables"].add(dedup_key)
            index["tables"].append({
                "number": number,
                "caption_text": caption,
                "block_id": str(block.get("block_id") or "").strip(),
                "heading_path": str(block.get("heading_path") or "").strip(),
                "line_start": int(block.get("line_start") or 0),
                "line_end": int(block.get("line_end") or 0),
                "kind": "table",
            })
        elif kind == "equation":
            number = int(block.get("number") or 0)
            if number <= 0:
                continue
            text = str(block.get("text") or "").strip()
            dedup_key = f"{number}|{text[:80]}"
            if dedup_key in seen_texts["equations"]:
                continue
            seen_texts["equations"].add(dedup_key)
            index["equations"].append({
                "number": number,
                "text_fragment": text[:200],
                "block_id": str(block.get("block_id") or "").strip(),
                "heading_path": str(block.get("heading_path") or "").strip(),
                "line_start": int(block.get("line_start") or 0),
                "line_end": int(block.get("line_end") or 0),
                "kind": "equation",
            })
        elif kind == "paragraph" and int(block.get("paper_figure_number") or 0) > 0:
            caption_blocks.append(block)

    # Merge caption blocks into figure entries.
    for cb in caption_blocks:
        number = int(cb.get("paper_figure_number") or 0)
        figure_scope = str(cb.get("figure_scope") or "main").strip().lower() or "main"
        figure_key = str(cb.get("figure_key") or f"{figure_scope}:{number}").strip()
        caption_text = str(cb.get("caption_text") or "").strip()
        if not caption_text:
            caption_text = str(cb.get("text") or "").strip()[:300]
        if number > 0 and caption_text:
            if figure_key in figure_entries:
                existing = figure_entries[figure_key]
                existing_caption = str(existing.get("caption_text") or "").strip()
                # Only replace if the caption block has richer text.
                if len(caption_text) > len(existing_caption):
                    existing["caption_text"] = caption_text
            else:
                caption_parent_heading = _ANCHOR_HEADING_TAIL_RE.sub("", str(cb.get("heading_path") or "").strip()).strip()
                figure_entries[figure_key] = {
                    "number": number,
                    "figure_scope": figure_scope,
                    "figure_key": figure_key,
                    "caption_text": caption_text,
                    "block_id": str(cb.get("block_id") or "").strip(),
                    "heading_path": caption_parent_heading or str(cb.get("heading_path") or "").strip(),
                    "line_start": int(cb.get("line_start") or 0),
                    "line_end": int(cb.get("line_end") or 0),
                    "kind": "figure",
                }

    # Add deduplicated figure entries to index.
    for figure_key in sorted(figure_entries.keys(), key=lambda key: (int(figure_entries[key].get("number") or 0), key)):
        entry = figure_entries[figure_key]
        number = int(entry.get("number") or 0)
        caption = str(entry.get("caption_text") or "").strip()
        # The same display number and caption text can legitimately occur in
        # different namespaces (for example Figure 5 and Extended Data Figure
        # 5).  Identity, rather than caption wording, is the deduplication key.
        dedup_key = figure_key
        if dedup_key in seen_texts["figures"]:
            continue
        seen_texts["figures"].add(dedup_key)
        index["figures"].append(entry)

    return index


def source_blocks_to_reader_anchors(blocks: list[SourceBlock]) -> list[dict]:
    out: list[dict] = []
    for block in blocks or []:
        rec = {
            "anchor_id": str(block.get("anchor_id") or "").strip(),
            "block_id": str(block.get("block_id") or "").strip(),
            "kind": str(block.get("kind") or "").strip(),
            "heading_path": str(block.get("heading_path") or "").strip(),
            "text": str(block.get("text") or ""),
            "line_start": int(block.get("line_start") or 0),
            "line_end": int(block.get("line_end") or 0),
        }
        if int(block.get("number") or 0) > 0:
            rec["number"] = int(block.get("number") or 0)
        if int(block.get("heading_level") or 0) > 0:
            rec["heading_level"] = int(block.get("heading_level") or 0)
        if str(block.get("figure_id") or "").strip():
            rec["figure_id"] = str(block.get("figure_id") or "").strip()
        if int(block.get("paper_figure_number") or 0) > 0:
            rec["paper_figure_number"] = int(block.get("paper_figure_number") or 0)
        if str(block.get("figure_scope") or "").strip():
            rec["figure_scope"] = str(block.get("figure_scope") or "").strip()
        if str(block.get("figure_key") or "").strip():
            rec["figure_key"] = str(block.get("figure_key") or "").strip()
        if str(block.get("figure_role") or "").strip():
            rec["figure_role"] = str(block.get("figure_role") or "").strip()
        out.append(rec)
    return out


def load_source_blocks(md_path: Path | str, *, md_text: str | None = None) -> list[SourceBlock]:
    path = Path(str(md_path or "")).expanduser()
    if md_text is None:
        return load_source_blocks_cached(path)
    return build_source_blocks(
        md_text,
        doc_id=doc_id_for_path(path),
        figure_meta_by_asset=_load_figure_identity_by_asset(path),
    )


def load_source_blocks_cached(md_path: Path | str) -> list[SourceBlock]:
    """
    Cache SourceBlocks in-process keyed by path+mtime+size.
    This is a hot path for paper-guide targeted scans, and re-parsing full markdown
    on every request can add noticeable latency on large docs.
    """
    path = Path(str(md_path or "")).expanduser()
    figure_index_path = path.parent / "assets" / "figure_index.json"
    try:
        st = path.stat()
        key = f"{str(path)}|{st.st_mtime_ns}|{int(st.st_size)}"
        try:
            fig_st = figure_index_path.stat()
            key += f"|{fig_st.st_mtime_ns}|{int(fig_st.st_size)}"
        except Exception:
            pass
    except Exception:
        key = str(path)

    lock: threading.Lock = getattr(RUNTIME, "CACHE_LOCK", threading.Lock())
    cache: dict = getattr(RUNTIME, "CACHE", {})
    with lock:
        bucket = cache.setdefault("source_blocks_v1", {})
        v = bucket.get(key)
    if isinstance(v, list) and v:
        return v

    try:
        md_text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        md_text = ""
    figure_meta_by_asset = _load_figure_identity_by_asset(path)
    blocks = build_source_blocks(
        md_text,
        doc_id=doc_id_for_path(path),
        figure_meta_by_asset=figure_meta_by_asset,
    ) if md_text else []

    # Also build and cache the anchor index alongside the blocks.
    anchor_idx = build_anchor_index(blocks)

    with lock:
        bucket = cache.setdefault("source_blocks_v1", {})
        bucket[key] = blocks
        bucket[key + "//anchor_idx"] = anchor_idx
        if len(bucket) > 120:
            # Drop oldest insertion order (Py>=3.7).
            for k in list(bucket.keys())[: max(1, len(bucket) // 2)]:
                bucket.pop(k, None)
    return blocks


def load_anchor_index_cached(md_path: Path | str) -> dict[str, list[dict]]:
    """Return the anchor index for *md_path*, built+cached alongside SourceBlocks."""
    path = Path(str(md_path or "")).expanduser()
    figure_index_path = path.parent / "assets" / "figure_index.json"
    try:
        st = path.stat()
        key = f"{str(path)}|{st.st_mtime_ns}|{int(st.st_size)}"
        try:
            fig_st = figure_index_path.stat()
            key += f"|{fig_st.st_mtime_ns}|{int(fig_st.st_size)}"
        except Exception:
            pass
    except Exception:
        key = str(path)

    lock: threading.Lock = getattr(RUNTIME, "CACHE_LOCK", threading.Lock())
    cache: dict = getattr(RUNTIME, "CACHE", {})
    with lock:
        bucket = cache.setdefault("source_blocks_v1", {})
        cached = bucket.get(key + "//anchor_idx")
        if isinstance(cached, dict) and (cached.get("figures") or cached.get("tables") or cached.get("equations")):
            return cached

    # Build blocks (which also caches both blocks and anchor index).
    load_source_blocks_cached(path)
    # Second read is now cached.
    with lock:
        bucket = cache.setdefault("source_blocks_v1", {})
        cached = bucket.get(key + "//anchor_idx")
        if isinstance(cached, dict):
            return cached
    return {"figures": [], "tables": [], "equations": []}


def match_source_blocks(
    blocks: list[SourceBlock],
    *,
    snippet: str = "",
    heading_path: str = "",
    prefer_kind: str = "",
    target_number: int = 0,
    limit: int = 3,
    score_floor: float | None = None,
) -> list[dict]:
    query = normalize_inline_markdown(snippet)
    heading = normalize_inline_markdown(heading_path)
    prefer_kind_norm = str(prefer_kind or "").strip().lower()
    if (not query) and (not heading) and int(target_number or 0) <= 0:
        return []

    ranked: list[dict] = []
    query_norm = normalize_match_text(query)
    for block in blocks or []:
        text = str(block.get("text") or "")
        if not text:
            continue
        block_kind = str(block.get("kind") or "").strip().lower()
        score = 0.0
        if query:
            score += _token_overlap_score(query, text)
            text_norm = normalize_match_text(text)
            if query_norm and text_norm:
                if text_norm.find(query_norm) >= 0:
                    score += 0.78
                head = query_norm[: min(72, len(query_norm))]
                if len(head) >= 20 and text_norm.find(head) >= 0:
                    score += 0.24
            if has_equation_signal(query) or has_equation_signal(text):
                score += 0.82 * _formula_overlap_score(query, text)
        if heading:
            score += 0.34 * _heading_overlap_score(heading, str(block.get("heading_path") or ""))
        if int(target_number or 0) > 0:
            if prefer_kind_norm == "figure" or block_kind == "figure" or str(block.get("figure_role") or "").strip().lower() == "caption":
                score += _figure_number_score(block, int(target_number))
            else:
                score += _equation_number_score(block, int(target_number))
        if prefer_kind_norm and block_kind == prefer_kind_norm:
            score += 0.18
        if has_equation_signal(query) and block_kind == "equation":
            score += 0.24
        ranked.append({"block": block, "score": float(score)})

    ranked.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
    if not ranked:
        return []

    if int(target_number or 0) > 0:
        floor = 0.28
    elif has_equation_signal(query):
        floor = 0.18
    elif query:
        floor = 0.22
    else:
        floor = 0.42
    if score_floor is not None:
        try:
            floor = max(0.0, float(score_floor))
        except Exception:
            pass

    out: list[dict] = []
    seen: set[str] = set()
    for row in ranked:
        score = float(row.get("score") or 0.0)
        block = row.get("block")
        if not isinstance(block, dict):
            continue
        block_id = str(block.get("block_id") or "").strip()
        if (not block_id) or (block_id in seen) or score < floor:
            continue
        seen.add(block_id)
        out.append({"score": score, "block": block})
        if len(out) >= max(1, int(limit)):
            break
    return out


def split_answer_segments(answer_markdown: str) -> list[dict]:
    lines = str(answer_markdown or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    segments: list[dict] = []
    buf: list[str] = []
    segment_kind = "paragraph"
    in_fence = False

    def push(kind: str, raw_text: str) -> None:
        raw = str(raw_text or "").strip()
        if not raw:
            return
        text = normalize_inline_markdown(raw)
        if len(text) < 10:
            return
        segments.append(
            {
                "kind": kind,
                "raw_text": raw[:4000],
                "raw_markdown": raw[:4000],
                "text": text[:1600],
                "snippet_key": normalize_match_text(text[:360]),
            }
        )

    def flush() -> None:
        nonlocal buf, segment_kind
        if not buf:
            return
        push(segment_kind, "\n".join(buf))
        buf = []
        segment_kind = "paragraph"

    for raw in lines:
        line = str(raw or "")
        if _MD_FENCE_RE.match(line):
            if in_fence:
                in_fence = False
                flush()
            else:
                flush()
                in_fence = True
            continue
        if in_fence:
            continue
        if not line.strip():
            flush()
            continue
        if _MD_HEADING_RE.match(line):
            flush()
            continue
        list_match = _MD_LIST_RE.match(line)
        if list_match:
            flush()
            push("list_item", str(list_match.group(2) or ""))
            continue
        if _MD_TABLE_RE.match(line):
            flush()
            push("table", line)
            continue
        quote_match = _MD_BLOCKQUOTE_RE.match(line)
        if quote_match:
            flush()
            push("blockquote", str(quote_match.group(1) or ""))
            continue
        segment_kind = "paragraph"
        buf.append(line)
    flush()
    return segments
