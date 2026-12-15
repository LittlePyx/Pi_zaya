from __future__ import annotations

import re
from typing import Any

import fitz

from kb.pdf_page_access import get_pdf_text

_DEDICATED_MATH_FONT_RE = re.compile(
    r"(?:cmmi|cmsy|cmex|msam|msbm|eufm|eurm|cambriamath|stixmath|latinmodernmath|mathtime|mtmi|mtsy)",
    flags=re.IGNORECASE,
)
_MATH_UNICODE_RE = re.compile(r"[∑∫∮∂∇≈≠≤≥±×÷∈∉⊂⊃⊆⊇∪∩∀∃∞∝√λμσΩαβγδεθπφψωΔΣΠΦΨ]")
_DISPLAY_EQ_CUE_RE = re.compile(r"(?:\(\s*\d{1,2}[a-z]?\s*\)\s*$|=\s*[-+∑∫√∂∇])", flags=re.MULTILINE)
_TABLE_OR_FIG_CAPTION_RE = re.compile(
    r"(?:^|\n)\s*(?:table|tab\.|figure|fig\.|表|图)\s*[0-9IVX]+",
    flags=re.IGNORECASE,
)
_VISION_CAPABLE_MODEL_RE = re.compile(
    r"(?:vl|vision|gpt-4o|gpt-4\.1|gpt-5|gemini|claude-3|pixtral|qvq)",
    flags=re.IGNORECASE,
)


def is_vision_llm_configured(settings: Any) -> bool:
    if settings is None:
        return False
    vision_key = str(getattr(settings, "vision_api_key", "") or "").strip()
    if not vision_key:
        return False
    uses_fallback = bool(getattr(settings, "vision_uses_text_fallback", False))
    if not uses_fallback:
        return True
    vision_model = str(getattr(settings, "vision_model", "") or "").strip()
    return bool(_VISION_CAPABLE_MODEL_RE.search(vision_model))


def _page_is_multi_column(blocks: list[tuple[Any, ...]], page_width: float) -> bool:
    if page_width <= 0:
        return False
    left_blocks: list[tuple[float, float]] = []
    right_blocks: list[tuple[float, float]] = []
    for blk in blocks:
        if len(blk) < 5:
            continue
        x0, y0, x1, y1, text = float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]), str(blk[4] or "").strip()
        if len(text) < 24:
            continue
        width_ratio = (x1 - x0) / page_width
        if width_ratio > 0.56:
            continue
        if x1 <= page_width * 0.54 and x0 >= page_width * 0.03:
            left_blocks.append((y0, y1))
        elif x0 >= page_width * 0.46 and x1 <= page_width * 0.97:
            right_blocks.append((y0, y1))
    if len(left_blocks) < 2 or len(right_blocks) < 2:
        return False
    left_min = min(y0 for y0, _ in left_blocks)
    left_max = max(y1 for _, y1 in left_blocks)
    right_min = min(y0 for y0, _ in right_blocks)
    right_max = max(y1 for _, y1 in right_blocks)
    overlap = min(left_max, right_max) - max(left_min, right_min)
    return overlap > 40.0


def _select_sample_page_indices(total_pages: int, max_sample_pages: int) -> list[int]:
    if total_pages <= 0:
        return []
    cap = min(max(1, int(max_sample_pages or 6)), total_pages)
    if total_pages <= cap:
        return list(range(total_pages))
    raw_candidates = [
        0,
        1,
        2,
        total_pages // 3,
        (2 * total_pages) // 3,
        max(0, total_pages - 2),
    ]
    out: list[int] = []
    for idx in raw_candidates:
        if 0 <= idx < total_pages and idx not in out:
            out.append(idx)
        if len(out) >= cap:
            break
    for idx in range(total_pages):
        if len(out) >= cap:
            break
        if idx not in out:
            out.append(idx)
    return sorted(out)


def inspect_pdf_layout_complexity(
    data: bytes,
    *,
    settings: Any = None,
    max_sample_pages: int = 6,
) -> dict[str, Any]:
    """Fast (<20ms) pre-conversion probe detecting scanned or dense-equation multi-column PDFs."""
    vision_configured = is_vision_llm_configured(settings)
    default_payload: dict[str, Any] = {
        "page_count": 0,
        "sampled_pages": 0,
        "multi_column_pages": 0,
        "math_signal_pages": 0,
        "figure_or_table_pages": 0,
        "scanned_low_text_pages": 0,
        "complexity_level": "simple",
        "recommend_vision_llm": False,
        "reasons": [],
        "vision_configured": vision_configured,
    }
    if not data:
        return default_payload

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception:
        return default_payload

    try:
        total_pages = int(doc.page_count or 0)
        sample_indices = _select_sample_page_indices(total_pages, max_sample_pages)
        sample_count = len(sample_indices)
        multi_col = 0
        math_pages = 0
        fig_table_pages = 0
        scanned_pages = 0

        for page_idx in sample_indices:
            page = doc.load_page(page_idx)
            rect = page.rect
            blocks = get_pdf_text(page, "blocks") or []
            text_parts = [
                str(blk[4] or "")
                for blk in blocks
                if len(blk) >= 5 and (len(blk) < 7 or int(blk[6] or 0) == 0)
            ]
            text = "\n".join(text_parts)

            if _page_is_multi_column(blocks, float(rect.width)):
                multi_col += 1

            fonts = page.get_fonts(full=False) or []
            dedicated_math_fonts = sum(
                1
                for font in fonts
                if _DEDICATED_MATH_FONT_RE.search(str(font[3] if len(font) > 3 else ""))
            )
            math_symbols = len(_MATH_UNICODE_RE.findall(text))
            eq_cues = len(_DISPLAY_EQ_CUE_RE.findall(text))
            if (
                math_symbols >= 18
                or (dedicated_math_fonts >= 2 and (math_symbols >= 8 or eq_cues >= 3))
                or (dedicated_math_fonts >= 1 and math_symbols >= 12)
            ):
                math_pages += 1

            images = page.get_images(full=False) or []
            has_caption = bool(_TABLE_OR_FIG_CAPTION_RE.search(text))
            if images or has_caption:
                fig_table_pages += 1

            stripped_chars = len(re.sub(r"\s+", "", text))
            if stripped_chars < 40 and len(images) >= 1:
                scanned_pages += 1

        reasons: list[str] = []
        if scanned_pages >= 1:
            reasons.append("scanned_pages")
        if multi_col >= 1:
            reasons.append("multi_column")
        if math_pages >= 1:
            reasons.append("dense_math")
        if fig_table_pages >= 2:
            reasons.append("tables_or_figures")

        high_risk_equation_layout = bool(
            (math_pages >= 2 and (multi_col >= 1 or fig_table_pages >= 2))
            or math_pages >= 3
        )
        if scanned_pages >= 1 or high_risk_equation_layout:
            level = "complex"
            recommend_vision = True
        elif multi_col >= 1 or math_pages >= 1 or fig_table_pages >= 2:
            level = "moderate"
            recommend_vision = False
        else:
            level = "simple"
            recommend_vision = False

        return {
            "page_count": total_pages,
            "sampled_pages": sample_count,
            "multi_column_pages": multi_col,
            "math_signal_pages": math_pages,
            "figure_or_table_pages": fig_table_pages,
            "scanned_low_text_pages": scanned_pages,
            "complexity_level": level,
            "recommend_vision_llm": recommend_vision,
            "reasons": reasons,
            "vision_configured": vision_configured,
        }
    except Exception:
        return default_payload
    finally:
        try:
            doc.close()
        except Exception:
            pass
