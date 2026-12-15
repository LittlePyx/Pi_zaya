from __future__ import annotations

import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

from kb.pdf_page_access import get_pdf_text

try:
    import fitz
except ImportError:
    fitz = None

from .scan_preprocessing import prepare_scan_png, scan_render_dpi
from .layout_analysis import _detect_column_split_x, detect_body_font_size
from .models import TextBlock
from .pdf_reference_text import consecutive_reference_chain_positions
from .tables import _extract_tables_by_layout, _page_maybe_has_table_from_dict
from .text_utils import _normalize_text


_PDF_LINEBREAK_COMPOUND_RIGHT_WORDS = {
    "aware",
    "based",
    "dependent",
    "dimensional",
    "driven",
    "field",
    "first",
    "free",
    "guided",
    "informed",
    "level",
    "limited",
    "of",
    "off",
    "order",
    "pixel",
    "powered",
    "related",
    "resolved",
    "specific",
    "time",
    "to",
    "trained",
}


def repair_pdf_linebreak_hyphenation(text: str) -> str:
    """Repair PDF line-wrap artifacts while retaining common real compounds."""
    normalized = str(text or "")

    def _replace(match: re.Match[str]) -> str:
        left = match.group(1)
        right = match.group(2)
        if right.lower() in _PDF_LINEBREAK_COMPOUND_RIGHT_WORDS:
            return f"{left}-{right}"
        return f"{left}{right}"

    return re.sub(r"\b([A-Za-z]{2,})-\s+([a-z]{2,})\b", _replace, normalized)


def is_probable_page_number_block(block: TextBlock, *, page_w: float, page_h: float) -> bool:
    try:
        x0, y0, x1, y1 = (float(v) for v in block.bbox)
    except Exception:
        return False
    txt = _normalize_text(getattr(block, "text", "") or "").strip()
    if not re.fullmatch(r"\d{1,4}", txt):
        return False
    if (y0 + y1) * 0.5 < page_h * 0.92:
        return False
    cx = (x0 + x1) * 0.5
    if abs(cx - (page_w * 0.5)) > page_w * 0.12:
        return False
    return (x1 - x0) <= page_w * 0.10


def structured_crop_lane_for_bbox(
    bbox: tuple[float, float, float, float],
    *,
    page_w: float,
    col_split: float,
) -> str:
    x0, _, x1, _ = (float(v) for v in bbox)
    w = max(0.0, x1 - x0)
    cross_margin = max(18.0, page_w * 0.11)
    crosses = x0 < (col_split - cross_margin) and x1 > (col_split + cross_margin)
    if w >= page_w * 0.72 or (crosses and w >= page_w * 0.48):
        return "full"
    return "left" if ((x0 + x1) * 0.5) < col_split else "right"


def expand_structured_crop_rect(
    rect: "fitz.Rect",
    *,
    lane: str,
    page_w: float,
    page_h: float,
    col_split: float,
) -> "fitz.Rect":
    r = fitz.Rect(rect)
    x_pad = max(6.0, page_w * 0.012)
    y_pad = max(4.0, page_h * 0.008)
    gutter = max(8.0, page_w * 0.018)
    x0 = max(0.0, float(r.x0) - x_pad)
    y0 = max(0.0, float(r.y0) - y_pad)
    x1 = min(float(page_w), float(r.x1) + x_pad)
    y1 = min(float(page_h), float(r.y1) + y_pad)
    if lane == "left":
        x1 = min(x1, float(col_split) - gutter)
    elif lane == "right":
        x0 = max(x0, float(col_split) + gutter)
    return fitz.Rect(x0, y0, max(x0 + 1.0, x1), max(y0 + 1.0, y1))


def fallback_markdown_from_blocks(blocks: list[TextBlock]) -> str:
    if not blocks:
        return ""
    parts: list[str] = []
    for block in blocks:
        if bool(getattr(block, "is_table", False)) and getattr(block, "table_markdown", None):
            md = str(block.table_markdown or "").strip()
            if md:
                parts.append(md)
            continue
        txt = repair_pdf_linebreak_hyphenation(
            _normalize_text(str(getattr(block, "text", "") or ""))
        ).strip()
        if (not txt) or txt == "[TABLE]":
            continue
        lvl = str(getattr(block, "heading_level", "") or "").strip()
        m_lvl = re.fullmatch(r"\[H([1-6])\]", lvl)
        if m_lvl:
            parts.append(("#" * int(m_lvl.group(1))) + f" {txt}")
        elif bool(getattr(block, "is_caption", False)) and (not txt.startswith("*")):
            parts.append(f"*{txt}*")
        else:
            parts.append(txt)
    return repair_pdf_linebreak_hyphenation(
        "\n\n".join(p for p in parts if p.strip()).strip()
    )


def _union_items(items: list[dict]) -> "fitz.Rect":
    r = fitz.Rect(items[0]["rect"])
    for row in items[1:]:
        r |= fitz.Rect(row["rect"])
    return r


def _cluster_by_gap(items: list[dict], *, max_gap: float) -> list[list[dict]]:
    if not items:
        return []
    items = sorted(items, key=lambda row: (float(row["rect"].y0), float(row["rect"].x0)))
    groups: list[list[dict]] = [[items[0]]]
    for row in items[1:]:
        prev = groups[-1][-1]
        gap = float(row["rect"].y0) - float(prev["rect"].y1)
        if gap <= max_gap:
            groups[-1].append(row)
        else:
            groups.append([row])
    return groups


def _build_structured_crop_regions(
    converter,
    *,
    blocks: list[TextBlock],
    page_w: float,
    page_h: float,
    col_split: float,
) -> list[dict]:
    annotated: list[dict] = []
    for block in blocks:
        try:
            bbox = tuple(float(v) for v in block.bbox)
        except Exception:
            continue
        lane = structured_crop_lane_for_bbox(
            bbox,
            page_w=page_w,
            col_split=float(col_split),
        )
        annotated.append(
            {
                "block": block,
                "lane": lane,
                "rect": fitz.Rect(bbox),
            }
        )
    if len(annotated) < 3:
        return []

    full_items = [row for row in annotated if row["lane"] == "full"]
    full_groups = _cluster_by_gap(full_items, max_gap=max(8.0, page_h * 0.015))
    full_group_rects = [{"blocks": grp, "rect": _union_items(grp)} for grp in full_groups if grp]

    regions: list[dict] = []
    order_idx = 0
    cursor_y = 0.0

    def _append_interval_regions(y_start: float, y_end: float) -> None:
        nonlocal order_idx
        if y_end <= y_start + 2.0:
            return
        segment_rows = []
        for row in annotated:
            if row["lane"] == "full":
                continue
            cy = (float(row["rect"].y0) + float(row["rect"].y1)) * 0.5
            if y_start <= cy <= y_end:
                segment_rows.append(row)
        if not segment_rows:
            return
        for lane in ("left", "right"):
            lane_rows = [row for row in segment_rows if row["lane"] == lane]
            if not lane_rows:
                continue
            order_idx += 1
            region_blocks = [row["block"] for row in lane_rows]
            rect = expand_structured_crop_rect(
                _union_items(lane_rows),
                lane=lane,
                page_w=page_w,
                page_h=page_h,
                col_split=float(col_split),
            )
            regions.append(
                {
                    "order": order_idx,
                    "lane": lane,
                    "rect": rect,
                    "blocks": region_blocks,
                    "fallback_md": fallback_markdown_from_blocks(region_blocks),
                }
            )

    for fg in sorted(full_group_rects, key=lambda row: (float(row["rect"].y0), float(row["rect"].x0))):
        _append_interval_regions(cursor_y, float(fg["rect"].y0) - 2.0)
        order_idx += 1
        fg_blocks = [row["block"] for row in fg["blocks"]]
        regions.append(
            {
                "order": order_idx,
                "lane": "full",
                "rect": expand_structured_crop_rect(
                    fg["rect"],
                    lane="full",
                    page_w=page_w,
                    page_h=page_h,
                    col_split=float(col_split),
                ),
                "blocks": fg_blocks,
                "fallback_md": fallback_markdown_from_blocks(fg_blocks),
            }
        )
        cursor_y = float(fg["rect"].y1) + 2.0

    _append_interval_regions(cursor_y, float(page_h))
    return [row for row in regions if row.get("fallback_md") or row.get("blocks")]


def _resolve_layout_crop_dpi(converter) -> int:
    try:
        raw_dpi = str(os.environ.get("KB_PDF_VISION_DPI", "") or "").strip()
        dpi = int(raw_dpi) if raw_dpi else 0
    except Exception:
        dpi = 0
    if dpi <= 0:
        try:
            dpi = int((getattr(converter, "_active_speed_config", None) or {}).get("dpi", 220) or 220)
        except Exception:
            dpi = int(getattr(converter, "dpi", 220) or 220)
    return max(220, min(420, int(dpi)))


def _table_presence_key(table_md: str) -> str:
    lines = [ln.strip() for ln in (table_md or "").splitlines() if ln.strip()]
    for ln in lines:
        if ln.startswith("|") and "---" in ln:
            continue
        if ln.startswith("|"):
            key = re.sub(r"[|`*_]", " ", _normalize_text(ln))
            key = re.sub(r"\s+", " ", key).strip().lower()
            if key:
                return key[:160]
    key = re.sub(r"[|`*_]", " ", _normalize_text(table_md or ""))
    key = re.sub(r"\s+", " ", key).strip().lower()
    return key[:160]


def _merge_missing_tables_back_into_region_markdown(md_part: str, *, blocks: list[TextBlock]) -> str:
    table_rows: list[tuple[int, str]] = []
    for pos, block in enumerate(blocks or []):
        if bool(getattr(block, "is_table", False)) and getattr(block, "table_markdown", None):
            table_rows.append((pos, str(block.table_markdown or "").strip()))
    if not table_rows:
        return md_part

    md_norm = re.sub(r"\s+", " ", _normalize_text(md_part or "")).strip().lower()
    missing_tables: list[tuple[int, str]] = []
    for pos, table_md in table_rows:
        key = _table_presence_key(table_md)
        if key and key in md_norm:
            continue
        missing_tables.append((pos, table_md))
    if not missing_tables:
        return md_part

    first_non_table_idx = next(
        (
            idx for idx, block in enumerate(blocks or [])
            if not bool(getattr(block, "is_table", False))
        ),
        len(blocks or []),
    )
    prefix_tables = [table_md for pos, table_md in missing_tables if pos <= first_non_table_idx]
    suffix_tables = [table_md for pos, table_md in missing_tables if pos > first_non_table_idx]
    return "\n\n".join(
        part for part in (
            *(prefix_tables or []),
            md_part,
            *(suffix_tables or []),
        )
        if part
    ).strip()


def _is_substantial_text_block(block: TextBlock, *, page_w: float) -> bool:
    try:
        x0, y0, x1, y1 = (float(v) for v in block.bbox)
    except Exception:
        return False
    width = max(0.0, x1 - x0)
    height = max(0.0, y1 - y0)
    if width < page_w * 0.18 or width >= page_w * 0.62:
        return False
    if height < 34.0:
        return False
    text = _normalize_text(str(getattr(block, "text", "") or "")).strip()
    if len(text) < 36:
        return False
    if bool(getattr(block, "is_table", False)) or bool(getattr(block, "is_math", False)):
        return False
    return True


def _is_probable_running_header_footer_block(block: TextBlock, *, page_w: float, page_h: float) -> bool:
    try:
        x0, y0, x1, y1 = (float(v) for v in block.bbox)
    except Exception:
        return False
    text = _normalize_text(str(getattr(block, "text", "") or "")).strip()
    if not text:
        return False
    is_top_or_bottom_edge = float(y1) <= page_h * 0.09 or float(y0) >= page_h * 0.94
    if not is_top_or_bottom_edge:
        return False
    width = max(0.0, x1 - x0)
    if width < page_w * 0.55:
        return False
    if re.search(r"\bpage\s+\d+\s+of\s+\d+\b", text, flags=re.IGNORECASE):
        return True
    if re.search(r"\blight:\s*science\s*&\s*applications\b", text, flags=re.IGNORECASE):
        return True
    return False


def _looks_like_section_opening_text(text: str) -> bool:
    t = _normalize_text(text or "").strip()
    if not t:
        return False
    return bool(
        re.match(
            r"^(?:results?|discussion|materials?\s+and\s+methods?|methods?|conclusion|experimental|principle)\b",
            t,
            flags=re.IGNORECASE,
        )
    )


def _has_cross_column_reading_order_risk(
    blocks: list[TextBlock],
    *,
    page_w: float,
    page_h: float,
    col_split: float,
) -> bool:
    left_blocks: list[TextBlock] = []
    right_blocks: list[TextBlock] = []
    for block in blocks or []:
        if not _is_substantial_text_block(block, page_w=page_w):
            continue
        cx = (float(block.bbox[0]) + float(block.bbox[2])) * 0.5
        if cx < float(col_split):
            left_blocks.append(block)
        else:
            right_blocks.append(block)
    if not left_blocks or not right_blocks:
        return False

    same_row_tol = max(18.0, page_h * 0.025)
    for left in left_blocks:
        left_text = _normalize_text(str(getattr(left, "text", "") or "")).strip()
        if _looks_like_section_opening_text(left_text):
            continue
        ly0, ly1 = float(left.bbox[1]), float(left.bbox[3])
        for right in right_blocks:
            ry0, ry1 = float(right.bbox[1]), float(right.bbox[3])
            if abs(ly0 - ry0) > same_row_tol:
                continue
            y_overlap = min(ly1, ry1) - max(ly0, ry0)
            if y_overlap < 28.0:
                continue
            right_text = _normalize_text(str(getattr(right, "text", "") or "")).strip()
            if _looks_like_section_opening_text(right_text):
                return True
            if bool(getattr(right, "heading_level", None)) and (not bool(getattr(left, "heading_level", None))):
                return True
    return False


_REFERENCE_ENTRY_AUTHOR_RE = re.compile(
    r"(?<!\w)\[\s*(\d{1,4})\s*\]\s+(?=(?:[A-Z]\.\s*){1,4}|[A-Z][A-Za-z'\-]{2,},)"
)


def _has_mixed_reference_tail(blocks: list[TextBlock], *, page_h: float) -> bool:
    """Detect a body page that transitions into a numbered bibliography.

    This is deliberately stricter than reference-page detection: at least three
    consecutive author-style entries must occur after a substantial body prefix.
    Such pages need two-column crop ordering without being mislabeled as a pure
    references page (which would drop conclusions, acknowledgements, or keywords).
    """
    candidates: list[tuple[float, str, int]] = []
    for block in blocks or []:
        text = _normalize_text(str(getattr(block, "text", "") or "")).strip()
        matches = list(_REFERENCE_ENTRY_AUTHOR_RE.finditer(text))
        if len(matches) < 3:
            continue
        numbers = [int(match.group(1)) for match in matches]
        chain = consecutive_reference_chain_positions(numbers)
        if len(chain) < 3:
            continue
        first_match = matches[chain[0]]
        try:
            y0 = float(block.bbox[1])
        except Exception:
            y0 = 0.0
        candidates.append((y0, text[: first_match.start()].strip(), len(chain)))
    if not candidates:
        return False

    reference_y, same_block_prefix, _ = min(candidates, key=lambda row: row[0])
    if page_h > 0 and reference_y < page_h * 0.18:
        return False

    body_parts = [same_block_prefix] if same_block_prefix else []
    for block in blocks or []:
        text = _normalize_text(str(getattr(block, "text", "") or "")).strip()
        # In a two-column transition page the full left column precedes the
        # right-column bibliography even when its y coordinates extend lower.
        # Count every non-reference block, not only geometrically higher ones.
        if not text or _REFERENCE_ENTRY_AUTHOR_RE.search(text):
            continue
        body_parts.append(text)
    body_text = " ".join(body_parts).strip()
    body_chars = len(body_text)
    body_words = len(re.findall(r"\b[A-Za-z]{2,}\b", body_text))
    return body_chars >= 800 and body_words >= 100


def _layout_crop_max_tokens_override(*, speed_mode: str, fallback_md: str) -> int:
    try:
        raw = str(os.environ.get("KB_PDF_VISION_LAYOUT_CROP_MAX_TOKENS", "") or "").strip()
        if raw:
            return max(1024, min(3072, int(raw)))
    except Exception:
        pass
    chars = len(str(fallback_md or ""))
    mode = str(speed_mode or "").strip().lower()
    if chars <= 2200:
        return 1536 if mode == "ultra_fast" else 2048
    if chars <= 4200:
        return 2048 if mode == "ultra_fast" else 2560
    return 2560 if mode == "ultra_fast" else 3072


def _safe_mixed_reference_local_markdown(
    converter,
    *,
    page,
    page_index: int,
    blocks: list[TextBlock],
    regions: list[dict],
) -> str | None:
    """Return source-backed Markdown only for a strong text-only transition page."""
    if any(bool(getattr(block, "is_table", False)) for block in blocks):
        return None
    parts = [str(row.get("fallback_md", "") or "").strip() for row in regions]
    if any(not part for part in parts):
        return None
    merged = repair_pdf_linebreak_hyphenation("\n\n".join(parts).strip())
    if len(merged) < 4500 or len(re.findall(r"\b[A-Za-z]{2,}\b", merged)) < 550:
        return None

    matches = list(_REFERENCE_ENTRY_AUTHOR_RE.finditer(merged))
    numbers = [int(match.group(1)) for match in matches]
    chain = consecutive_reference_chain_positions(numbers)
    if len(chain) < 8:
        return None
    first_ref = matches[chain[0]].start()
    if first_ref < 800:
        return None

    # Text-layer formula detection is the final safety gate. If the page has a
    # real display equation, retain VL OCR so LaTeX fidelity is not sacrificed.
    try:
        formula_candidates = converter._collect_display_math_candidates(
            page,
            page_index=page_index,
            is_references_page=False,
        )
    except Exception:
        return None
    if formula_candidates:
        return None
    return merged


def _ocr_layout_region(
    converter,
    *,
    page,
    page_index: int,
    total_pages: int,
    page_hint: str,
    speed_mode: str,
    dpi: int,
    region_count: int,
    row: dict,
    page_deadline: float | None = None,
) -> tuple[int, str]:
    rid = int(row["order"])
    lane = str(row["lane"])
    rect = fitz.Rect(row["rect"])
    blocks = list(row.get("blocks") or [])
    fallback_md = str(row.get("fallback_md", "") or "").strip()
    has_formula_blocks = any(bool(getattr(block, "is_math", False)) for block in blocks)
    if bool(row.get("source_backed_preferred")) and fallback_md:
        try:
            print(
                f"[VISION_DIRECT][LAYOUT] page {page_index+1} crop {rid}/{region_count} "
                f"({lane}) source-backed ({len(fallback_md)} chars)",
                flush=True,
            )
        except Exception:
            pass
        return rid, fallback_md
    render_dpi = int(dpi)
    if has_formula_blocks:
        try:
            configured_formula_dpi = int(str(os.environ.get("KB_PDF_VISION_FORMULA_DPI", "") or "0"))
        except Exception:
            configured_formula_dpi = 0
        render_dpi = max(render_dpi, configured_formula_dpi or 320)
        render_dpi = min(420, render_dpi)
    try:
        pix = page.get_pixmap(clip=rect, dpi=render_dpi, alpha=False)
        png = pix.tobytes("png")
        if row.get("preprocess_scan") and not has_formula_blocks:
            png = prepare_scan_png(png)
    except Exception:
        return rid, fallback_md
    if not png:
        return rid, fallback_md

    hint = (
        (page_hint + " " if page_hint else "")
        + f"This is structured crop {rid}/{region_count} from a paper page. "
          f"It covers the {lane} layout region only. "
          "Output only the content visible in this crop, in normal reading order, as Markdown. "
          "Preserve formulas, tables, captions, and headings exactly when present. "
          "Do not invent or repeat content from other regions."
    )
    if has_formula_blocks:
        hint += (
            " This crop contains a display equation. Transcribe every summation index, "
            "subscript, superscript, operator, and equation number; keep variable-definition "
            "prose outside the display-math delimiters."
        )
    t0 = time.time()
    budget = getattr(converter.llm_worker, "vision_page_budget", None)
    budget_ctx = (
        budget(speed_mode, deadline=page_deadline)
        if callable(budget) and page_deadline is not None
        else nullcontext()
    )
    with budget_ctx:
        md_part = converter.llm_worker.call_llm_page_to_markdown(
            png,
            page_number=page_index,
            total_pages=total_pages,
            hint=hint,
            speed_mode=speed_mode,
            is_references_page=False,
            max_tokens_override=_layout_crop_max_tokens_override(
                speed_mode=speed_mode,
                fallback_md=fallback_md,
            ),
        )
    if md_part and converter._looks_fragmented_math_output(md_part):
        # Keep the layout-safe crop boundary and retry only this lane.  Falling
        # straight back to whole-page OCR can recover the formula while
        # reintroducing the original right-column-before-left-column failure.
        retry_hint = converter._vision_math_retry_hint(hint)
        retry_budget_ctx = (
            budget(
                "normal" if str(speed_mode or "").strip().lower() == "ultra_fast" else speed_mode,
                deadline=page_deadline,
            )
            if callable(budget) and page_deadline is not None
            else nullcontext()
        )
        try:
            with retry_budget_ctx:
                md_retry = converter.llm_worker.call_llm_page_to_markdown(
                    png,
                    page_number=page_index,
                    total_pages=total_pages,
                    hint=retry_hint,
                    speed_mode=(
                        "normal"
                        if str(speed_mode or "").strip().lower() == "ultra_fast"
                        else speed_mode
                    ),
                    is_references_page=False,
                    max_tokens_override=_layout_crop_max_tokens_override(
                        speed_mode="normal",
                        fallback_md=fallback_md,
                    ),
                )
        except Exception:
            md_retry = None
        if md_retry:
            md_part = md_retry
    md_part = (md_part or "").strip() or fallback_md
    if has_formula_blocks and "$$" in md_part:
        first_math_index = next(
            (idx for idx, block in enumerate(blocks) if bool(getattr(block, "is_math", False))),
            -1,
        )
        if first_math_index > 0:
            source_prefix = fallback_markdown_from_blocks(blocks[:first_math_index]).strip()
            math_offset = md_part.find("$$")
            if source_prefix and math_offset >= 0:
                # Text-layer prose is more faithful for the cross-column
                # continuation immediately before a formula.  Keep VL only for
                # the equation and the math-sensitive definition that follows.
                md_part = source_prefix + "\n\n" + md_part[math_offset:].lstrip()
    md_part = _merge_missing_tables_back_into_region_markdown(md_part, blocks=blocks)
    try:
        print(
            f"[VISION_DIRECT][LAYOUT] page {page_index+1} crop {rid}/{region_count} ({lane}) done ({time.time()-t0:.1f}s, {len(md_part)} chars)",
            flush=True,
        )
    except Exception:
        pass
    return rid, md_part


def convert_page_with_layout_crops(
    converter,
    *,
    page,
    page_index: int,
    total_pages: int,
    page_hint: str,
    speed_mode: str,
    pdf_path: Path,
    assets_dir: Path,
    image_names: list[str],
    visual_rects: Optional[list["fitz.Rect"]] = None,
) -> Optional[str]:
    if page is None:
        return None
    visual_rects = [fitz.Rect(rect) for rect in (visual_rects or [])]
    # Older callers only supplied asset names.  Without the source rectangles
    # we cannot safely exclude figure-internal text from column OCR.
    if image_names and not visual_rects:
        return None
    if page_index == 0:
        return None
    manual_mode = bool(converter._vision_layout_crop_mode_enabled())

    try:
        page_w = float(page.rect.width)
        page_h = float(page.rect.height)
    except Exception:
        return None
    if page_w <= 2 or page_h <= 2:
        return None

    try:
        page_dict = get_pdf_text(page, "dict") or {}
    except Exception:
        page_dict = {}
    has_table_hint = bool(_page_maybe_has_table_from_dict(page_dict))
    tables = []
    if has_table_hint:
        try:
            setattr(page, "has_table_hint", bool(has_table_hint))
        except Exception:
            pass
        try:
            tables = _extract_tables_by_layout(
                page,
                pdf_path=pdf_path,
                page_index=page_index,
                visual_rects=visual_rects,
                use_pdfplumber_fallback=True,
                page_dict=page_dict,
            )
        except Exception:
            tables = []

    try:
        body_size = detect_body_font_size([page], page_dicts=[page_dict])
    except Exception:
        body_size = 10.0

    try:
        blocks = converter._extract_text_blocks(
            page,
            page_index=page_index,
            body_size=body_size,
            tables=tables,
            visual_rects=visual_rects,
            assets_dir=assets_dir,
            is_references_page=False,
            page_dict=page_dict,
        )
    except Exception:
        return None
    blocks = [
        b for b in (blocks or [])
        if not is_probable_page_number_block(b, page_w=page_w, page_h=page_h)
        and not _is_probable_running_header_footer_block(b, page_w=page_w, page_h=page_h)
    ]
    if len(blocks) < 3:
        return None

    col_split = _detect_column_split_x(blocks, page_width=page_w)
    if col_split is None:
        return None

    cross_column_risk = _has_cross_column_reading_order_risk(
        blocks,
        page_w=page_w,
        page_h=page_h,
        col_split=float(col_split),
    )
    mixed_reference_tail = _has_mixed_reference_tail(blocks, page_h=page_h)
    wide_figure_column_transition = bool(
        image_names
        and any(
            float(rect.width) >= page_w * 0.68
            and float(rect.y0) <= page_h * 0.28
            and float(rect.y1) <= page_h * 0.78
            for rect in visual_rects
        )
    )
    if (
        (not tables)
        and (not manual_mode)
        and (not cross_column_risk)
        and (not mixed_reference_tail)
        and (not wide_figure_column_transition)
    ):
        return None

    regions = _build_structured_crop_regions(
        converter,
        blocks=blocks,
        page_w=page_w,
        page_h=page_h,
        col_split=float(col_split),
    )
    if len(regions) <= 1:
        return None

    right_has_formula = any(
        str(row.get("lane") or "") == "right"
        and any(bool(getattr(block, "is_math", False)) for block in list(row.get("blocks") or []))
        for row in regions
    )
    if wide_figure_column_transition and right_has_formula:
        for row in regions:
            lane = str(row.get("lane") or "")
            blocks_in_region = list(row.get("blocks") or [])
            if lane in {"full", "left"} and not any(
                bool(getattr(block, "is_math", False)) or bool(getattr(block, "is_table", False))
                for block in blocks_in_region
            ):
                row["source_backed_preferred"] = True

    if mixed_reference_tail and (not tables):
        local_md = _safe_mixed_reference_local_markdown(
            converter,
            page=page,
            page_index=page_index,
            blocks=blocks,
            regions=regions,
        )
        if local_md:
            try:
                print(
                    f"[VISION_DIRECT][LAYOUT] page {page_index+1}: source-backed mixed-reference fastpath "
                    f"({len(regions)} regions, {len(local_md)} chars)",
                    flush=True,
                )
            except Exception:
                pass
            return local_md

    dpi = _resolve_layout_crop_dpi(converter)
    scan_dpi = scan_render_dpi(page, speed_mode, dpi)
    if scan_dpi:
        dpi = scan_dpi
        regions = [dict(row, preprocess_scan=True) for row in regions]
    try:
        print(
            f"[VISION_DIRECT][LAYOUT] page {page_index+1}: structured crop mode enabled "
            f"({len(regions)} crops, dpi={int(dpi)}, tables={int(bool(tables))}, "
            f"risk={int(bool(cross_column_risk))}, mixed_refs={int(bool(mixed_reference_tail))}, "
            f"figure_columns={int(bool(wide_figure_column_transition))})",
            flush=True,
        )
    except Exception:
        pass

    ordered_md: dict[int, str] = {}
    region_count = len(regions)
    deadline_getter = getattr(converter.llm_worker, "current_vision_page_deadline", None)
    page_deadline = deadline_getter() if callable(deadline_getter) else None
    max_workers = min(4, max(1, region_count))
    if max_workers <= 1:
        for row in regions:
            rid, md_part = _ocr_layout_region(
                converter,
                page=page,
                page_index=page_index,
                total_pages=total_pages,
                page_hint=page_hint,
                speed_mode=speed_mode,
                dpi=dpi,
                region_count=region_count,
                row=row,
                page_deadline=page_deadline,
            )
            if md_part:
                ordered_md[rid] = md_part
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(
                    _ocr_layout_region,
                    converter,
                    page=page,
                    page_index=page_index,
                    total_pages=total_pages,
                    page_hint=page_hint,
                    speed_mode=speed_mode,
                    dpi=dpi,
                    region_count=region_count,
                    row=row,
                    page_deadline=page_deadline,
                )
                for row in regions
            ]
            for fut in as_completed(futs):
                try:
                    rid, md_part = fut.result()
                except Exception:
                    continue
                if md_part:
                    ordered_md[rid] = md_part

    parts = [ordered_md[k].strip() for k in sorted(ordered_md.keys()) if ordered_md.get(k)]
    if not parts:
        return None
    merged = repair_pdf_linebreak_hyphenation(
        "\n\n".join(part for part in parts if part).strip()
    )
    return merged or None
