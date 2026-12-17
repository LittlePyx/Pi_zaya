from __future__ import annotations

import re
import time
from pathlib import Path
from typing import List, Tuple

from kb.caption_mentions import narrative_mention
from kb.pdf_page_access import get_pdf_text

try:
    import fitz
except ImportError:
    fitz = None

from .block_classifier import _looks_like_code_block, _looks_like_math_block
from .geometry_utils import _bbox_width, _rect_area, _rect_intersection_area, _union_rect
from .figure_assets import figure_asset_needs_refresh, resolve_figure_asset_dpi
from .plot_panels import crop_plan, match_panel_captions
from .vector_figures import separate_tables
from .heuristics import (
    _is_caption_like_text,
    _is_noise_line,
    _is_non_body_metadata_text,
    _looks_like_equation_text,
    detect_header_tag,
)
from .inline_math_prose import InlineProse
from .page_footnotes import order_page_notes
from .layout_analysis import _detect_column_split_x, _is_frontmatter_noise_line, sort_blocks_reading_order
from .models import TextBlock
from .numbered_displays import separate_displays
from .measured_displays import PrintedEstimates
from .page_corner_numbers import drop_corner_number
from .page_line_classification import contains_prose_assignment, looks_like_mixed_math_prose_line
from .pdf_inline_measurements import inline_measurements
from .pdf_math_geometry import coalesce_baseline_lines, order_measurement_labels
from .pdf_numeric_spans import line_text as _source_line_text
from .pdf_script_runs import prose_relation
from .printed_caption_flow import caption_flow, caption_offset, joined_comparisons, wraps_prose
from .printed_titles import contact_blocks, front_matter_line, printed_emphasis, printed_title
from .table_source_lines import keep_table_captions
from .text_utils import _normalize_text


def _split_running_title(lines: list[dict], repeated: set[str]) -> bool:
    """Recognize repeated side-by-side title and publisher fragments before span spacing."""
    if not repeated or not 2 <= len(lines) <= 4 or any(not line.get("bbox") for line in lines):
        return False
    boxes = sorted((fitz.Rect(line["bbox"]) for line in lines), key=lambda r: r.x0)
    if (max(r.y0 for r in boxes) - min(r.y0 for r in boxes) > 3
            or any(b.x0 - a.x1 < 8 for a, b in zip(boxes, boxes[1:]))):
        return False
    segments = [
        _normalize_text("".join(str(s.get("text") or "") for s in line.get("spans") or ())).strip()
        for line in lines
    ]
    return (all(s in repeated and not _is_caption_like_text(s) for s in segments)
            and any(len(re.findall(r"[^\W\d_]", s)) >= 16 for s in segments))


def _join_attested_wraps(lines: list[tuple], spellings: frozenset[str]) -> str:
    """Use only unambiguous spellings printed elsewhere in this PDF."""
    endings = [text + " " for _, text in lines]
    pairs = set()
    for _, line in lines:
        tokens = line.split()
        pairs.update(zip(tokens, tokens[1:]))
    for i, (box, text) in enumerate(lines[:-1]):
        if not text.endswith("-"):
            continue
        following, continuation = lines[i + 1]
        step = following.y0 - box.y0
        if (min(box.x1, following.x1) <= max(box.x0, following.x0)
                or not 0.5 * box.height < step < 1.8 * box.height):
            continue
        left = re.search(r"(?<![\w/-])([A-Za-z]{2,})-$", text)
        compound = re.match(r"([a-z][a-zA-Z]+(?:-[A-Za-z]{2,}){1,2})(?![\w/-])", continuation)
        if left and compound:
            # A second physical hyphen is part of the following token.
            # Keep the complete compound only if independently printed.
            a, b = left[1], compound[1]
            if a + "-" + b in spellings and a + b not in spellings:
                endings[i] = text
            continue
        right = re.match(r"([a-z][a-zA-Z]+)(?![\w/-])", continuation)
        if not left or not right:
            continue
        a, b = left[1], right[1]
        if len(a + b) < 6 or a.lower() in {"re", "co", "non", "pre", "post", "self"}:
            continue
        if a + b in spellings and a + "-" + b not in spellings:
            endings[i] = text[:-1]
        elif (a, b) in pairs and a + b not in spellings:
            # A repeated two-word term in this very paragraph is evidence
            # against fusing the words. Retain the printed hyphen.
            endings[i] = text
    return "".join(endings).strip()


def extract_text_blocks(
    converter,
    page,
    page_index: int,
    body_size: float,
    tables: List[Tuple["fitz.Rect", str]],
    visual_rects: List["fitz.Rect"],
    assets_dir: Path,
    is_references_page: bool = False,
    page_dict: dict | None = None,
    caption_candidates: list[dict] | None = None,
) -> List[TextBlock]:
    extract_start = time.time()

    text_blocks = []
    # Identity links are local to this extraction, never written to metadata.
    measurement_pairs: set[tuple[int, int]] = set()
    # Get raw blocks
    step_start = time.time()
    page_dict = page_dict if page_dict is not None else get_pdf_text(page, "dict")
    raw_blocks = page_dict.get("blocks", []) if isinstance(page_dict, dict) else []
    print(f"    [Page {page_index+1}] get_text('dict'): {time.time()-step_start:.2f}s, {len(raw_blocks)} raw blocks", flush=True)

    W = float(page.rect.width)
    H = float(page.rect.height)

    line_boxes = converter._collect_page_text_line_boxes(page)
    panels, ordinary = crop_plan(converter, page, visual_rects, caption_candidates, line_boxes, page_dict=page_dict)
    tables, panels = separate_tables(page, page_dict, tables, panels)
    printed_captions: dict[tuple[float, ...], str] = {}

    # MuPDF can return a single block for an entire grid and its caption.
    # Exclude table lines before coalescing, keeping any prose outside the grid.
    def inside_table(line: dict) -> bool:
        if not tables or not line.get("bbox"):
            return False
        rect = fitz.Rect(line["bbox"])
        return any(_rect_intersection_area(rect, box) > _rect_area(rect) * 0.5 for box, _ in tables)

    inline_prose = InlineProse(page)
    measurements = PrintedEstimates(page)
    if not is_references_page:
        raw_blocks = inline_measurements(page, raw_blocks)

        def excluded(line):
            return inside_table(line) or any(fitz.Rect(line["bbox"]).intersects(r) for r in visual_rects)

        raw_blocks = measurements.blocks(raw_blocks, excluded)
        raw_blocks = separate_displays(raw_blocks, excluded)
    contacts = contact_blocks(raw_blocks, H) if page_index == 0 and not is_references_page else set()
    for index, b in enumerate(raw_blocks):
        if index in contacts:
            continue
        bbox = fitz.Rect(b["bbox"])

        # Check overlap with figures
        is_masked = False
        for ig in visual_rects:
            if _rect_intersection_area(bbox, ig) > _rect_area(bbox) * 0.5:
                is_masked = True
                break
        if is_masked:
            continue

        # Process lines: keep MuPDF line structure. A single raw block often contains
        # both display equations and a following prose explanation ("where ...").
        # If we flatten everything with spaces, the equation and prose become inseparable.
        max_size = 0.0
        is_bold = False

        if "lines" not in b:
            continue
        if page_index > 0 and bbox.y1 <= .08 * H and _split_running_title(b["lines"], converter.noise_texts):
            continue

        line_items: list[tuple["fitz.Rect", str]] = []
        prose_runs: dict[int, list[dict]] = {}
        assignments: set[int] = set()

        def _line_overlaps_visual(line_rect: "fitz.Rect", line_text: str) -> bool:
            try:
                if _is_caption_like_text(line_text):
                    return False
            except Exception:
                pass
            line_area = max(1.0, _rect_area(line_rect))
            for vr in visual_rects:
                try:
                    inter = _rect_intersection_area(line_rect, vr)
                except Exception:
                    inter = 0.0
                if inter <= 0.0:
                    continue
                if (inter / line_area) >= 0.40:
                    return True
            return False

        def _looks_like_running_header_footer_line(line_rect: "fitz.Rect", line_text: str) -> bool:
            norm = _normalize_text(line_text).strip()
            if not norm:
                return False
            if not (float(line_rect.y1) <= H * 0.09 or float(line_rect.y0) >= H * 0.94):
                return False
            has_page_marker = bool(re.search(r"\bpage\s+\d+\s+of\s+\d+\b", norm, flags=re.IGNORECASE))
            has_journal_marker = bool(
                re.search(
                    r"\b(?:light:\s*science\s*&\s*applications|optics express|nature photonics|natural photonics|advanced science news)\b",
                    norm,
                    flags=re.IGNORECASE,
                )
            )
            has_volume_marker = bool(re.search(r"\(\d{4}\)\s+\d+[:\s]\d+", norm))
            if has_page_marker and (has_journal_marker or has_volume_marker):
                return True
            if float(line_rect.width) < W * 0.55:
                return False
            if has_page_marker:
                return True
            if has_journal_marker:
                return True
            return False

        def _looks_like_footer_page_number_line(line_rect: "fitz.Rect", line_text: str) -> bool:
            norm = _normalize_text(line_text).strip()
            if not re.fullmatch(r"\d{1,4}", norm):
                return False
            cy = (float(line_rect.y0) + float(line_rect.y1)) * 0.5
            if cy < H * 0.92:
                return False
            cx = (float(line_rect.x0) + float(line_rect.x1)) * 0.5
            if abs(cx - (W * 0.5)) > W * 0.12:
                return False
            return float(line_rect.width) <= W * 0.10

        raw_lines = [line for line in b["lines"] if not inside_table(line)]
        spellings = getattr(converter, "_source_spellings", None)
        title = printed_title(raw_lines, H, body_size) if page_index == 0 and not is_references_page else []
        if title:
            # Keep explicit word gaps between separate runs of the same row.
            for line, text in zip(raw_lines, title):
                rect = fitz.Rect(line["bbox"])
                line_items.append((rect, text))
                assignments.add(id(rect))
            max_size = max(s["size"] for line in raw_lines for s in line["spans"])
        source_lines = [] if title else coalesce_baseline_lines(raw_lines)
        if not is_references_page and len(raw_lines) == len(b["lines"]):
            source_lines = inline_prose.rows(joined_comparisons(source_lines))
        for l in source_lines:
            spans = l.get("spans") or []
            for s in spans:
                t = (s.get("text") or "")
                if not t.strip():
                    continue
                # Track font size/bold
                try:
                    size = float(s.get("size") or 0.0)
                except Exception:
                    size = 0.0
                try:
                    font = str(s.get("font") or "").lower()
                except Exception:
                    font = ""
                if size > max_size:
                    max_size = size
                if ("bold" in font) or ("dubai-bold" in font):
                    is_bold = True
            emphasized = printed_emphasis(l, H, spellings) if page_index == 0 else ""
            line_text = emphasized or l.get("printed_comparison") or _source_line_text(spans)
            if not line_text:
                continue
            try:
                lb = fitz.Rect(l.get("bbox"))
            except Exception:
                lb = bbox
            if _looks_like_running_header_footer_line(lb, line_text):
                continue
            if _looks_like_footer_page_number_line(lb, line_text):
                continue
            if _line_overlaps_visual(lb, line_text):
                continue
            line_items.append((lb, line_text))
            if page_index == 0 and front_matter_line(line_text):
                assignments.add(id(lb))
            elif l.get("verified_prose"):
                assignments.add(id(lb))
            elif not is_references_page and prose_relation(spans):
                prose_runs[id(lb)] = spans
                assignments.add(id(lb))
            elif re.search(r"[\ufb00-\ufb06]", line_text) or ("=" in line_text and len(spans) >= 3):
                prose_runs[id(lb)] = spans
                if not is_references_page and contains_prose_assignment(line_text, spans):
                    assignments.add(id(lb))

        if not line_items:
            continue

        if (not is_references_page and not title and len(raw_lines) == len(b["lines"])
                and len(line_items) == len(source_lines) and (estimates := measurements.rows(raw_lines))):
            for row in estimates:
                bounds = fitz.Rect()
                for line in raw_lines[row.start:row.stop]:
                    bounds.include_rect(line["bbox"])
                text_blocks.append(TextBlock(bbox=tuple(bounds), text=row.text, max_font_size=max_size,
                                             verified_estimate=True))
            continue

        # Split this raw block into sub-blocks by line-type (math-like vs prose-like).
        # This prevents "equation + where paragraph" from becoming one giant math block.

        def _is_math_line(txt: str) -> bool:
            tt = (txt or "").strip()
            if not tt:
                return False
            low = tt.lower()
            if is_references_page:
                if re.match(r"^\s*(?:\[\s*\d{1,4}\s*\]|\d{1,4}\.\s+[A-Z])", tt):
                    return False
                if re.search(r"\b(?:19|20)\d{2}\b", tt) and len(re.findall(r"\b[A-Za-z]{2,}\b", tt)) >= 4:
                    return False
            if looks_like_mixed_math_prose_line(tt):
                return False
            # Captions should never be merged into equations.
            try:
                if _is_caption_like_text(tt):
                    return False
            except Exception:
                pass
            # Prose explanation lines commonly start with "where/with/and" and include many words.
            try:
                word_n0 = len(re.findall(r"\b[A-Za-z]{2,}\b", tt))
                if (low.startswith("where ") or low.startswith("with ") or low.startswith("and ")) and word_n0 >= 6:
                    return False
                # Long sentence-like lines with few hard equation anchors are usually prose.
                if word_n0 >= 14 and ("=" not in tt) and ("\\sum" not in tt) and ("\\int" not in tt):
                    return False
            except Exception:
                pass
            # Numbered section headings should not be treated as math even if OCR
            # heuristics are tempted by the leading numeral.
            if re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z][A-Za-z0-9\-\s]{1,80}$", tt):
                return False
            # Citation-rich prose lines are common in papers and should not be wrapped
            # into display math just because they contain brackets and a few symbols.
            try:
                cite_n = len(re.findall(r"\[\s*\d{1,4}(?:\s*[,;\-\u2013]\s*\d{1,4})*\s*\]", tt))
                word_n = len(re.findall(r"\b[A-Za-z]{2,}\b", tt))
                hard_math_n = len(re.findall(r"(?:=|\\sum|\\int|\\frac|\\sqrt|\^|_|[\u2208\u2264\u2265\u2248\u00D7\u00B7\u03A3\u2212\u222B])", tt))
                if word_n >= 6 and (cite_n >= 1 or tt.endswith((".", ":", ";", ","))) and hard_math_n <= 1:
                    return False
                if word_n >= 8 and hard_math_n == 0:
                    return False
            except Exception:
                pass
            if _looks_like_math_block([tt]):
                return True
            if _looks_like_equation_text(tt):
                return True
            # Extra: short symbol-heavy lines are usually equation lines
            sym_n = len(re.findall(r"[=+\-*/^_{}\\\[\]]|[\u2208\u2264\u2265\u2248\u00D7\u00B7\u03A3\u2212\u222B]", tt))
            word_n = len(re.findall(r"\b[A-Za-z]{2,}\b", tt))
            if len(tt) <= 80 and sym_n >= 3 and word_n <= 10:
                return True
            return False

        groups: list[tuple[bool, list[tuple["fitz.Rect", str]]]] = []
        cur_is_math = False
        cur: list[tuple["fitz.Rect", str]] = []
        if (panels and not is_references_page and len(raw_lines) == len(b["lines"])
                and len(line_items) == len(source_lines)):
            for first, second in zip(line_items, line_items[1:]):
                if wraps_prose(first, second):
                    assignments.update((id(first[0]), id(second[0])))
        for lr, lt in line_items:
            m = id(lr) not in assignments and _is_math_line(lt)
            if not cur:
                cur_is_math = m
            starts_statement = bool(re.match(
                r"^(?:Proposition|Theorem|Lemma|Corollary|Definition)\b", lt, re.I
            ))
            if cur and (m != cur_is_math or starts_statement):
                groups.append((cur_is_math, cur))
                cur = []
                cur_is_math = m
            cur.append((lr, lt))
        if cur:
            groups.append((cur_is_math, cur))

        offset = caption_offset(line_items, panels)
        if (not is_references_page and groups and len(raw_lines) == len(b["lines"])
                and len(line_items) == len(source_lines) and _is_caption_like_text(line_items[offset][1])):
            flow = caption_flow(source_lines[offset:], caption_candidates, page=page)
            if flow and (offset or len(groups) > 1 or len(panels) > 1 or any("$" in value for _, value in flow.rows)):
                paragraph = [(fitz.Rect(rect), value) for rect, value in flow.rows]
                words = set(re.findall(r"(?<![\w/-])[A-Za-z]{4,}(?![\w/-])", " ".join(v for _, v in paragraph)))
                text = _join_attested_wraps(paragraph, words.union(spellings or ()))
                printed_captions[flow.bbox] = text
                groups = [(False, [item]) for item in line_items[:offset]]
                groups.append((False, [(_union_rect([r for r, _ in paragraph]), text)]))

        start = len(text_blocks)
        for group_is_math_hint, group_lines in groups:
            try:
                rects = [rr for rr, _ in group_lines]
                group_bbox = _union_rect(rects) or rects[0]
            except Exception:
                group_bbox = group_lines[0][0]

            # For heuristics like heading/caption/noise detection we want a flat string.
            full_text_space = " ".join(x for _, x in group_lines).strip()
            if not full_text_space:
                continue
            pre_is_caption = _is_caption_like_text(full_text_space)
            is_label = page_index == 0 and front_matter_line(full_text_space)

            def _looks_like_figure_internal_label() -> bool:
                if pre_is_caption or (not visual_rects):
                    return False
                norm = _normalize_text(full_text_space).strip()
                if not norm:
                    return False
                rect = fitz.Rect(group_bbox)
                cx = (float(rect.x0) + float(rect.x1)) / 2.0
                cy = (float(rect.y0) + float(rect.y1)) / 2.0
                pad = max(18.0, min(float(W), float(H)) * 0.022)
                near_visual = False
                for vr in visual_rects:
                    try:
                        ex = fitz.Rect(
                            float(vr.x0) - pad,
                            float(vr.y0) - pad,
                            float(vr.x1) + pad,
                            float(vr.y1) + pad,
                        )
                    except Exception:
                        continue
                    if (float(ex.x0) <= cx <= float(ex.x1)) and (float(ex.y0) <= cy <= float(ex.y1)):
                        near_visual = True
                        break
                    try:
                        if _rect_intersection_area(rect, ex) > 0.0:
                            near_visual = True
                            break
                    except Exception:
                        pass
                if not near_visual:
                    return False

                words = re.findall(r"[A-Za-z]{1,12}", norm)
                if len(norm) <= 24 and re.fullmatch(r"(?:[a-z]|[A-Z]{1,3})(?:\s*/\s*(?:[a-z]|[A-Z]{1,3}))*", norm):
                    return True
                if len(norm) <= 64 and len(words) <= 8 and (not re.search(r"[.!?;:]\s*$", norm)):
                    return True
                if (
                    len(norm) <= 72
                    and len(words) <= 10
                    and float(rect.height) <= max(18.0, float(H) * 0.04)
                    and float(max_size) <= float(body_size) + 1.6
                ):
                    return True
                return False

            # Source-level suppression: strip author/affiliation/journal metadata blocks
            # before they enter body reconstruction.
            if not pre_is_caption:
                if _looks_like_figure_internal_label():
                    continue
                if not title and _is_non_body_metadata_text(
                    full_text_space,
                    page_index=page_index,
                    y0=float(group_bbox.y0),
                    y1=float(group_bbox.y1),
                    page_height=float(H),
                    max_font_size=float(max_size),
                    body_font_size=float(body_size),
                    is_references_page=bool(is_references_page),
                ):
                    continue

            # Check if this looks like author information (should not be heading)
            # Pattern: "Name 1 , Name 2 , Name 3 , and Name 4 ,"
            if re.search(r"^\s*[A-Z][a-z]+\s+\d+\s*,.*\d+\s*,.*and.*\d+\s*,?\s*$", full_text_space):
                tb = TextBlock(
                    bbox=tuple(group_bbox),
                    text=full_text_space,
                    max_font_size=max_size,
                    is_bold=is_bold,
                    heading_level=None,
                    is_math=False,
                    is_code=False,
                    is_caption=False,
                )
                text_blocks.append(tb)
                continue

            # Detect math formulas, code blocks, and captions early
            is_math = False
            is_code = False
            is_caption = False

            # Check if this is a caption (Figure/Table caption)
            is_caption = bool(pre_is_caption or _is_caption_like_text(full_text_space))

            # Determine math/codelike. Prefer line-level hint to avoid misclassifying prose lines.
            if not is_caption:
                group_line_texts = [x for _, x in group_lines]
                is_math = bool(group_is_math_hint) or (
                    not any(id(rect) in assignments for rect, _ in group_lines)
                    and not looks_like_mixed_math_prose_line(full_text_space)
                    and _looks_like_math_block(group_line_texts)
                )
                if not is_math:
                    is_code = _looks_like_code_block(group_line_texts)
            # Preserve line breaks for math blocks for better repair/rendering.
            full_text = ("\n".join(x for _, x in group_lines) if is_math else full_text_space).strip()
            if not full_text:
                continue

            # Filter noise - check if in header/footer region
            is_header_footer = False
            header_threshold = H * 0.12  # Top 12% of page
            footer_threshold = H * 0.88  # Bottom 12% of page
            if group_bbox.y1 < header_threshold or group_bbox.y0 > footer_threshold:
                is_header_footer = True
                # Still allow if it's a major heading (e.g., section title at top of page)
                if not (max_size > body_size + 1.5 and is_bold and len(full_text_space) < 100):
                    if full_text_space in converter.noise_texts or _is_noise_line(full_text_space):
                        continue

            if full_text_space in converter.noise_texts:
                continue
            if _is_frontmatter_noise_line(full_text_space):
                continue
            if _is_noise_line(full_text_space) and not is_header_footer:
                continue

            # Detect heading (heuristic-based, LLM will refine later if available)
            # Skip heading detection if this is already classified as math, code, or caption
            heading_level = None
            if title and not (is_math or is_code or is_caption):
                heading_level = "[H1]"
            elif not (is_math or is_code or is_caption or is_label):
                # Additional check: very short text with numbers is likely formula, not heading
                text_stripped = full_text_space.strip()
                if len(text_stripped) <= 25 and not narrative_mention(text_stripped):
                    looks_like_numbered_heading = bool(
                        re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z]", text_stripped)
                    )
                    # Check for formula-like patterns more strictly
                    if (not looks_like_numbered_heading) and (
                       re.search(r"^\s*[A-Z]?\s*\d+\s*[a-z]", text_stripped) or \
                       re.search(r"^\s*\d+\s*[a-z]+\s*[+\-]", text_stripped) or \
                       re.search(r"^\s*[a-z]\s*\d+", text_stripped) or \
                       re.fullmatch(r"(?:[A-Za-z]\s+){1,4}[A-Za-z]", text_stripped) or \
                       (re.search(r"\d+.*[a-z]|[a-z].*\d+", text_stripped) and not re.search(r"[A-Z]{2,}", text_stripped) and "=" not in text_stripped)
                    ):
                        is_math = True  # Reclassify as math
                        is_caption = False
                        full_text = ("\n".join(x for _, x in group_lines)).strip()

                if not is_math:
                    heading_tag = detect_header_tag(
                        page_index=page_index,
                        text=full_text_space,
                        max_size=max_size,
                        is_bold=is_bold,
                        body_size=body_size,
                        page_width=W,
                        bbox=tuple(group_bbox),
                    )
                    if heading_tag:
                        heading_level = heading_tag

            # Apply source-backed spacing and inline scripts only after
            # layout and formula classification, using the original runs.
            if not (is_math or is_caption or is_code or is_references_page):
                prose = group_lines
                if prose_runs and not heading_level:
                    prose = [(r, _source_line_text(prose_runs[id(r)], prose=True) if id(r) in prose_runs else t)
                             for r, t in group_lines]
                    full_text = " ".join(t for _, t in prose).strip()
                if spellings and "- " in full_text:
                    full_text = _join_attested_wraps(prose, spellings)

            # Create Block with detected types
            tb = TextBlock(
                bbox=tuple(group_bbox),
                text=full_text,
                max_font_size=max_size,
                is_bold=is_bold,
                heading_level=heading_level,
                is_math=is_math,
                is_code=is_code,
                is_caption=is_caption,
            )
            text_blocks.append(tb)

        # A math block and a right-hand annotation can be split by
        # classification even though both came from the same raw PDF block.
        if not is_references_page and len(groups) == len(text_blocks) - start == 2:
            first, last = text_blocks[start:]
            if first.is_math and not last.is_math:
                measurement_pairs.add((id(first), id(last)))

    # Insert Tables as Blocks
    for rect, md in tables:
        tb = TextBlock(
            bbox=tuple(rect),
            text="[TABLE]",
            max_font_size=body_size,
            is_table=True,
            table_markdown=md,
        )
        text_blocks.append(tb)

    # Insert Images (Visual Rects) as Blocks
    step_start = time.time()
    # Filter out header/footer regions and crop properly
    header_threshold = H * 0.12
    footer_threshold = H * 0.88
    side_margin = W * 0.05  # 5% margin on sides

    # Detect column layout for proper image handling
    col_split = _detect_column_split_x(text_blocks, page_width=W) if text_blocks else None
    spanning_threshold = W * 0.55  # Full-width images span both columns
    if panels:
        visual_rects = [panel.frame for panel in panels]
    img_count = 0
    figure_entries: list[dict] = []
    for rect_idx, rect in enumerate(visual_rects):
        img_step_start = time.time()
        # Check if this is a full-width image (spans both columns or most of page)
        is_full_width = _rect_area(rect) >= (W * H * 0.40) or _bbox_width(tuple(rect)) >= spanning_threshold

        # Skip if in header/footer region (likely page numbers, headers)
        if rect.y1 < header_threshold or rect.y0 > footer_threshold:
            # Allow if it's a large figure (likely a real figure, not header/footer)
            if not is_full_width and _rect_area(rect) < (W * H * 0.15):  # Less than 15% of page area
                continue

        # Skip small edge artifacts (unless it's a full-width image)
        if not is_full_width:
            if rect.x0 < side_margin and rect.width < W * 0.1:
                continue
            if rect.x1 > W - side_margin and rect.width < W * 0.1:
                continue

        # For full-width images in double-column layout, ensure we capture the full width
        if is_full_width and col_split:
            # Expand rect to full width if it's close to spanning
            if _bbox_width(tuple(rect)) < W * 0.85:
                # It might be a full-width image that was detected as two separate rects
                # Keep original rect but ensure proper cropping
                pass

        cropped_rect = panels[rect_idx].clip if panels else ordinary(rect)
        if cropped_rect.width <= 0 or cropped_rect.height <= 0:
            continue

        # Save image with a dedicated user-visible figure DPI.
        # Use a stable per-page index to avoid filename collisions/overwrites on Windows.
        asset_number = (panels[rect_idx].asset_number if panels else None) or rect_idx + 1
        img_name = f"page_{page_index+1}_fig_{asset_number}.png"
        img_path = assets_dir / img_name
        used_clip = cropped_rect

        def _record_saved_asset(saved_clip: "fitz.Rect") -> None:
            nonlocal img_count
            tb = TextBlock(
                bbox=tuple(rect),
                text=f"![Figure](./assets/{img_name})",
                max_font_size=body_size,
            )
            text_blocks.append(tb)
            figure_entries.append(
                {
                    "asset_name": img_name,
                    "bbox": [float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)],
                    "crop_bbox": [float(saved_clip.x0), float(saved_clip.y0), float(saved_clip.x1), float(saved_clip.y1)],
                    **({"panel_label": panels[rect_idx].label} if panels and panels[rect_idx].label and saved_clip == panels[rect_idx].clip else {}),
                    "_text_block_index": len(text_blocks) - 1,
                }
            )
            img_count += 1

        # Use a higher DPI than OCR page renders so figures remain crisp in the reader.
        dpi = resolve_figure_asset_dpi(converter, base_dpi=getattr(converter, "dpi", 200))

        try:
            if not panels and not figure_asset_needs_refresh(img_path, clip_rect=used_clip, dpi=dpi):
                _record_saved_asset(used_clip)
                continue
        except Exception:
            pass

        try:
            pixmap_start = time.time()
            pix = page.get_pixmap(clip=cropped_rect, dpi=dpi)
            pixmap_time = time.time() - pixmap_start
            save_start = time.time()
            pix.save(img_path)
            save_time = time.time() - save_start
            if pixmap_time > 1.0 or save_time > 1.0:
                print(f"      [Page {page_index+1}] Image {rect_idx+1}/{len(visual_rects)}: get_pixmap={pixmap_time:.2f}s, save={save_time:.2f}s, size={cropped_rect.width:.0f}x{cropped_rect.height:.0f}", flush=True)
        except Exception as e:
            print(f"      [Page {page_index+1}] Image {rect_idx+1} get_pixmap failed: {e}", flush=True)
            # Fallback to original rect if crop fails
            try:
                used_clip = rect
                if not panels and not figure_asset_needs_refresh(img_path, clip_rect=used_clip, dpi=dpi):
                    _record_saved_asset(used_clip)
                    continue
                pix = page.get_pixmap(clip=rect, dpi=dpi)
                pix.save(img_path)
            except Exception:
                continue

        # Guard: don't emit broken markdown links.
        try:
            if (not img_path.exists()) or (img_path.stat().st_size < 256):
                continue
        except Exception:
            continue

        _record_saved_asset(used_clip)
        if time.time() - img_step_start > 0.5:
            print(f"      [Page {page_index+1}] Image {rect_idx+1} processing took {time.time()-img_step_start:.2f}s", flush=True)

    print(f"    [Page {page_index+1}] Image processing: {time.time()-step_start:.2f}s, processed {img_count}/{len(visual_rects)} images", flush=True)
    try:
        if figure_entries:
            cap_candidates = caption_candidates
            if cap_candidates is None:
                cap_candidates = converter._extract_page_figure_caption_candidates(page)
            figure_entries = match_panel_captions(converter, page, figure_entries, panels, cap_candidates)
            for ent in figure_entries:
                if printed := printed_captions.get(tuple(ent.get("caption_bbox") or ())):
                    ent["caption"] = printed
                try:
                    block_idx = int(ent.get("_text_block_index"))
                except Exception:
                    block_idx = -1
                if block_idx < 0 or block_idx >= len(text_blocks):
                    continue
                try:
                    fig_no = int(ent.get("fig_no") or 0)
                except Exception:
                    fig_no = 0
                if fig_no <= 0:
                    continue
                asset_name = str(ent.get("asset_name") or "").strip()
                if not asset_name:
                    continue
                text_blocks[block_idx].text = f"![Figure {fig_no}](./assets/{asset_name})"
        converter._persist_page_figure_metadata(
            assets_dir=assets_dir,
            page_index=page_index,
            figure_entries=figure_entries,
        )
    except Exception as e:
        print(f"    [Page {page_index+1}] Figure metadata persist skipped: {e}", flush=True)

    if panels and len(figure_entries) == len(panels) and all(
        list(panel.clip) == entry["crop_bbox"] for panel, entry in zip(panels, figure_entries)
    ):
        # Remove only labels already inside successfully saved panels. A
        # vector minus sign may otherwise become a positive "measurement".
        assets = {entry["_text_block_index"] for entry in figure_entries}
        text_blocks = [block for i, block in enumerate(text_blocks)
                       if i in assets or block.is_caption or block.is_table
                       or not any(p.clip.contains(fitz.Rect(block.bbox)) for p in panels)]

    # Sort reading order
    sort_start = time.time()
    sorted_blocks = keep_table_captions(sort_blocks_reading_order(text_blocks, page_width=W))
    if not is_references_page:
        sorted_blocks = order_measurement_labels(sorted_blocks, measurement_pairs)
        sorted_blocks = order_page_notes(page, sorted_blocks, raw_blocks, page_index + 1)
    # Corner numbers contribute to the same layout analysis as other
    # original lines. Suppress only the exact block after ordering figures.
    styles = getattr(converter, "_corner_numbers", None)
    if styles and not getattr(page, "rotation", 0):
        sorted_blocks = drop_corner_number(sorted_blocks, styles, raw_blocks, W, H, page_index + 1)
    print(f"    [Page {page_index+1}] Sort: {time.time()-sort_start:.2f}s", flush=True)
    print(f"    [Page {page_index+1}] _extract_text_blocks TOTAL: {time.time()-extract_start:.2f}s", flush=True)
    return sorted_blocks
