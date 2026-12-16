from __future__ import annotations

import json
import os
import re
import time
import traceback
from pathlib import Path

from kb.pdf_page_access import get_pdf_text

try:
    import fitz
except ImportError:
    fitz = None

from .geometry_utils import _overlap_1d, _rect_area
from .heuristics import _page_has_references_heading, _page_looks_like_references_content
from .layout_analysis import _collect_visual_rects, detect_body_font_size, page_has_full_page_image_layer
from .page_figure_metadata import infer_visual_rects_from_caption_candidates
from .tables import _extract_tables_by_layout, _page_maybe_has_table_from_dict
from .reference_markdown import has_body_before_references, normalize_references_page_text, restore_mixed_reference_tail
from .pipeline_render_markdown import render_blocks_to_markdown


def _safe_formula_candidate_rects(converter, page, *, page_index: int) -> list[tuple[float, float, float, float]]:
    """Return source-backed display-formula rectangles, excluding prose false positives."""
    try:
        candidates = converter._collect_display_math_candidates(
            page,
            page_index=page_index,
            is_references_page=False,
        )
    except Exception:
        return []

    out: list[tuple[float, float, float, float]] = []
    for candidate in candidates or []:
        text = re.sub(r"\s+", " ", str(candidate.get("text") or "")).strip()
        if not text:
            continue
        word_n = len(re.findall(r"\b[A-Za-z]{2,}\b", text))
        has_equals = "=" in text or "＝" in text
        has_eq_number = bool(re.search(r"\(\s*\d{1,4}\s*\)\s*$", text))
        has_strong_math = bool(
            re.search(r"(?:[∑∫∏√]|\\(?:sum|int|prod|frac|sqrt|exp|log)\b)", text)
        )
        if not (has_equals or has_eq_number or has_strong_math):
            continue
        if word_n >= 14 and not has_equals:
            continue
        try:
            rect = fitz.Rect(candidate.get("rect"))
        except Exception:
            continue
        if rect.width <= 2 or rect.height <= 2:
            continue
        out.append((float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)))
    return out


def _has_explicit_two_column_evidence(blocks, *, page_width: float, page_height: float) -> bool:
    """Require substantial text in both page halves with overlapping vertical flow."""
    mid = float(page_width) * 0.5
    left: list[tuple[float, float]] = []
    right: list[tuple[float, float]] = []
    for block in blocks or []:
        if bool(getattr(block, "is_table", False)) or bool(getattr(block, "is_code", False)):
            continue
        text = re.sub(r"\s+", " ", str(getattr(block, "text", "") or "")).strip()
        if len(text) < 36 or text.startswith("!["):
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in block.bbox)
        except Exception:
            continue
        width = max(0.0, x1 - x0)
        height = max(0.0, y1 - y0)
        if width < float(page_width) * 0.18 or width >= float(page_width) * 0.62:
            continue
        if height < max(18.0, float(page_height) * 0.02):
            continue
        target = left if ((x0 + x1) * 0.5) < mid else right
        target.append((y0, y1))
    if not left or not right:
        return False
    min_overlap = max(12.0, float(page_height) * 0.015)
    return any(min(ly1, ry1) - max(ly0, ry0) >= min_overlap for ly0, ly1 in left for ry0, ry1 in right)


def _sort_complex_fallback_blocks(blocks, *, page_width: float) -> list:
    """Keep full-width bands, then read each two-column band left before right."""
    if not blocks:
        return []
    mid = float(page_width) * 0.5
    spanning_width = float(page_width) * 0.62
    cross_margin = max(10.0, float(page_width) * 0.025)
    by_y = sorted(blocks, key=lambda block: (float(block.bbox[1]), float(block.bbox[0])))
    out: list = []
    segment: list = []

    def _is_spanning(block) -> bool:
        x0, _, x1, _ = (float(v) for v in block.bbox)
        width = max(0.0, x1 - x0)
        if width >= spanning_width:
            return True
        return x0 < (mid - cross_margin) and x1 > (mid + cross_margin)

    def _flush() -> None:
        if not segment:
            return
        left = [block for block in segment if (float(block.bbox[0]) + float(block.bbox[2])) * 0.5 < mid]
        right = [block for block in segment if (float(block.bbox[0]) + float(block.bbox[2])) * 0.5 >= mid]
        left.sort(key=lambda block: (float(block.bbox[1]), float(block.bbox[0])))
        right.sort(key=lambda block: (float(block.bbox[1]), float(block.bbox[0])))
        out.extend(left)
        out.extend(right)
        segment.clear()

    for block in by_y:
        if _is_spanning(block):
            _flush()
            out.append(block)
        else:
            segment.append(block)
    _flush()
    return out


def _prepare_safe_complex_fallback(converter, prepared: dict, page, *, page_index: int) -> None:
    """Enable screenshot-based formula degradation only for proven two-column formula pages."""
    if bool(prepared.get("is_references_page", False)):
        return
    blocks = list(prepared.get("blocks") or [])
    if not any(bool(getattr(block, "is_math", False)) for block in blocks):
        return
    try:
        page_width = float(page.rect.width)
        page_height = float(page.rect.height)
    except Exception:
        return
    if not _has_explicit_two_column_evidence(blocks, page_width=page_width, page_height=page_height):
        return
    formula_rects = _safe_formula_candidate_rects(converter, page, page_index=page_index)
    if not formula_rects:
        return
    prepared["blocks"] = _sort_complex_fallback_blocks(blocks, page_width=page_width)
    prepared["safe_complex_fallback"] = True
    prepared["safe_formula_rects"] = formula_rects
    print(
        f"  [Page {page_index+1}] Safe local fallback: two-column formula risk; "
        f"preserving {len(formula_rects)} equation region(s) as images",
        flush=True,
    )


def prepare_page_render_input(
    converter,
    page,
    page_index: int,
    pdf_path: Path,
    assets_dir: Path,
    allow_llm_enhance: bool = True,
    safe_complex_fallback: bool = False,
) -> dict:
    page_start = time.time()

    # MuPDF parsing is one of the largest page-local costs. Take one immutable
    # snapshot and share it with layout, references, tables, figures, and blocks.
    try:
        page_dict = get_pdf_text(page, "dict") or {}
    except Exception:
        page_dict = {}
    try:
        page_text = get_pdf_text(page, "text") or ""
    except Exception:
        page_text = ""

    # 1. Analyze Layout
    step_start = time.time()
    body_size = detect_body_font_size([page], page_dicts=[page_dict])
    print(f"  [Page {page_index+1}] Step 1 (layout analysis): {time.time()-step_start:.2f}s", flush=True)

    # 2. Check if this is a references page (for special handling)
    step_start = time.time()
    is_references_page = _page_has_references_heading(
        page,
        page_text=page_text,
        page_dict=page_dict,
    ) or _page_looks_like_references_content(page, page_text=page_text)
    reference_page_text = page_text if is_references_page else ""
    is_references_page = is_references_page and not has_body_before_references(page_text)
    print(f"  [Page {page_index+1}] Step 2 (refs check): {time.time()-step_start:.2f}s", flush=True)

    # 3. Extract specific rects (excluding header/footer regions)
    step_start = time.time()
    W = float(page.rect.width)
    H = float(page.rect.height)
    header_threshold = H * 0.12
    footer_threshold = H * 0.88
    scan_backed_page = page_has_full_page_image_layer(page, page_text=page_text)
    visual_rects = _collect_visual_rects(page, page_text=page_text)
    # Vector charts can be entirely missed by image and stroke detectors.
    caption_hint = not is_references_page and re.search(r"(?im)^\s*fig(?:ure)?\.?\s*\d", page_text)
    try:
        cap_candidates = (
            converter._extract_page_figure_caption_candidates(page, page_dict=page_dict)
            if (visual_rects or scan_backed_page or caption_hint)
            else []
        )
    except TypeError:
        try:
            cap_candidates = (
                converter._extract_page_figure_caption_candidates(page)
                if (visual_rects or scan_backed_page or caption_hint)
                else []
            )
        except Exception:
            cap_candidates = []
    except Exception:
        cap_candidates = []

    def _near_caption(rect: "fitz.Rect") -> bool:
        for cap in (cap_candidates or []):
            try:
                cr = fitz.Rect(cap.get("bbox"))
            except Exception:
                continue
            if cr.width <= 0 or cr.height <= 0:
                continue
            x_ov = _overlap_1d(float(rect.x0), float(rect.x1), float(cr.x0), float(cr.x1))
            min_w = max(1.0, min(float(rect.width), float(cr.width)))
            if (x_ov / min_w) < 0.30:
                continue
            below_gap = float(cr.y0) - float(rect.y1)
            above_gap = float(rect.y0) - float(cr.y1)
            if 0.0 <= below_gap <= max(80.0, H * 0.10):
                return True
            if 0.0 <= above_gap <= max(40.0, H * 0.05):
                return True
        return False

    # Filter visual rects in header/footer (unless they're large figures)
    visual_rects = [
        r for r in visual_rects
        if not (r.y1 < header_threshold or r.y0 > footer_threshold) or _rect_area(r) > (W * H * 0.15)
    ]
    filtered_visual_rects = []
    for r in visual_rects:
        area_ratio = _rect_area(r) / max(1.0, (W * H))
        wide_banner = float(r.width) >= W * 0.55 and float(r.height) <= H * 0.18 and float(r.y0) <= H * 0.28
        tiny_badge = area_ratio <= 0.015 and float(r.height) <= H * 0.08 and float(r.y0) <= H * 0.45
        if (wide_banner or tiny_badge) and (not _near_caption(r)):
            continue
        filtered_visual_rects.append(r)
    visual_rects = converter._split_visual_rects_by_internal_captions(
        page=page,
        visual_rects=filtered_visual_rects,
        caption_candidates=cap_candidates,
    )
    if (not visual_rects) and scan_backed_page and cap_candidates:
        visual_rects = infer_visual_rects_from_caption_candidates(page, cap_candidates)
    print(f"  [Page {page_index+1}] Step 3 (visual rects): {time.time()-step_start:.2f}s, found {len(visual_rects)} rects", flush=True)

    # 4. Extract Tables
    step_start = time.time()
    # We need to map table rects to avoid processing them as text
    try:
        # Fast hint gate to enable more aggressive table strategies on table-heavy pages.
        # This significantly improves table extraction for dense CVPR/ICCV two-column PDFs.
        try:
            has_table_hint = _page_maybe_has_table_from_dict(page_dict) if isinstance(page_dict, dict) else False
        except Exception:
            has_table_hint = False
        try:
            setattr(page, "has_table_hint", bool(has_table_hint))
        except Exception:
            pass

        tables_found = _extract_tables_by_layout(
            page,
            pdf_path=pdf_path,
            page_index=page_index,
            visual_rects=visual_rects,
            # Only enable pdfplumber fallback when page likely has a table.
            # If pdfplumber isn't installed, the fallback is a no-op.
            use_pdfplumber_fallback=bool(has_table_hint),
            page_dict=page_dict,
        )
        table_time = time.time() - step_start
        if table_time > 2.0:
            print(f"  [Page {page_index+1}] Step 4 (table extraction): {table_time:.2f}s (SLOW!), found {len(tables_found)} tables", flush=True)
        else:
            print(f"  [Page {page_index+1}] Step 4 (table extraction): {table_time:.2f}s, found {len(tables_found)} tables", flush=True)
    except Exception as e:
        print(f"  [Page {page_index+1}] Step 4 (table extraction) FAILED: {e}", flush=True)
        traceback.print_exc()
        tables_found = []

    # 5. Extract Text Blocks
    step_start = time.time()
    blocks = converter._extract_text_blocks(
        page,
        page_index=page_index,
        body_size=body_size,
        tables=tables_found,
        visual_rects=visual_rects,
        assets_dir=assets_dir,
        is_references_page=is_references_page,
        page_dict=page_dict,
        caption_candidates=cap_candidates,
    )
    print(f"  [Page {page_index+1}] Step 5 (text blocks): {time.time()-step_start:.2f}s, found {len(blocks)} blocks", flush=True)

    # 5.5 Merge split math fragments BEFORE any LLM work / rendering.
    # PDF extraction frequently splits a single equation into many tiny blocks ("N X", ", (5)", "r in R").
    # If we try to repair each fragment in isolation, LaTeX quality collapses.
    step_start = time.time()
    try:
        blocks = converter._merge_adjacent_math_fragments(blocks, page_wh=(page.rect.width, page.rect.height))
    except Exception:
        # Never fail conversion due to a heuristic merge.
        pass
    print(f"  [Page {page_index+1}] Step 5.5 (merge math frags): {time.time()-step_start:.2f}s, now {len(blocks)} blocks", flush=True)
    try:
        if bool(int(os.environ.get("KB_PDF_DEBUG_MATH", "0") or "0")):
            math_n0 = sum(1 for b in blocks if bool(getattr(b, "is_math", False)))
            code_n0 = sum(1 for b in blocks if bool(getattr(b, "is_code", False)))
            table_n0 = sum(1 for b in blocks if bool(getattr(b, "is_table", False)))
            print(
                f"  [Page {page_index+1}] Debug: blocks math={math_n0} code={code_n0} table={table_n0}",
                flush=True,
            )
    except Exception:
        pass

    # 6. LLM Classification / Repair
    step_start = time.time()
    speed_cfg = getattr(converter, "_active_speed_config", None) or {}
    if allow_llm_enhance and converter.cfg.llm and speed_cfg.get("use_llm_for_all", True):
        # Enhance blocks with LLM
        blocks = converter._enhance_blocks_with_llm(blocks, page_index, page)
        print(f"  [Page {page_index+1}] Step 6 (LLM enhance): {time.time()-step_start:.2f}s", flush=True)
    else:
        print(f"  [Page {page_index+1}] Step 6 (LLM enhance): skipped (no LLM or disabled)", flush=True)
    try:
        if bool(int(os.environ.get("KB_PDF_DEBUG_MATH", "0") or "0")):
            math_n1 = sum(1 for b in blocks if bool(getattr(b, "is_math", False)))
            print(f"  [Page {page_index+1}] Debug: after enhance math={math_n1}", flush=True)
    except Exception:
        pass

    # Re-run math fragment merge AFTER LLM classify.
    # The classifier often flips is_math flags on blocks that heuristics missed; merging again
    # prevents one display equation from being rendered as many tiny $$ blocks (bad LaTeX).
    try:
        if allow_llm_enhance and converter.cfg.llm and speed_cfg.get("use_llm_for_all", True):
            step_start2 = time.time()
            blocks = converter._merge_adjacent_math_fragments(blocks, page_wh=(page.rect.width, page.rect.height))
            if bool(int(os.environ.get("KB_PDF_DEBUG_MATH", "0") or "0")):
                math_n2 = sum(1 for b in blocks if bool(getattr(b, "is_math", False)))
                print(
                    f"  [Page {page_index+1}] Debug: post-enhance merge math={math_n2} blocks={len(blocks)} ({time.time()-step_start2:.2f}s)",
                    flush=True,
                )
    except Exception:
        pass

    page_no = int(page_index) + 1
    figure_meta_by_asset: dict[str, dict] = {}
    image_names: list[str] = []
    meta_path = assets_dir / f"page_{page_no}_fig_index.json"
    try:
        if meta_path.exists():
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            figures = payload.get("figures") if isinstance(payload, dict) else None
            if isinstance(figures, list):
                for item in figures:
                    if not isinstance(item, dict):
                        continue
                    asset_name = str(item.get("asset_name") or "").strip()
                    if not asset_name:
                        continue
                    figure_meta_by_asset[asset_name] = dict(item)
                image_names = [str(item.get("asset_name") or "").strip() for item in figures if isinstance(item, dict) and str(item.get("asset_name") or "").strip()]
    except Exception:
        figure_meta_by_asset = {}
        image_names = []

    prepared = {
        "blocks": blocks,
        "is_references_page": bool(is_references_page),
        "reference_page_text": reference_page_text,
        "image_names": image_names,
        "figure_meta_by_asset": figure_meta_by_asset,
        "pdf_path": str(pdf_path),
        "visual_rects": visual_rects,
        "prepare_elapsed": time.time() - page_start,
        "allow_llm_calls": bool(allow_llm_enhance),
    }
    if safe_complex_fallback:
        _prepare_safe_complex_fallback(converter, prepared, page, page_index=page_index)
    return prepared


def render_prepared_page(
    converter,
    *,
    prepared: dict,
    page,
    page_index: int,
    assets_dir: Path,
) -> str:
    step_start = time.time()
    blocks = list(prepared.get("blocks") or [])
    is_references_page = bool(prepared.get("is_references_page", False))
    reference_page_text = str(prepared.get("reference_page_text") or "")
    if is_references_page and reference_page_text.strip():
        result = normalize_references_page_text(reference_page_text)
    else:
        render_kwargs = {
            "page": page,
            "assets_dir": assets_dir,
            "is_references_page": is_references_page,
            "allow_llm_calls": bool(prepared.get("allow_llm_calls", True)),
        }
        if bool(prepared.get("safe_complex_fallback", False)):
            result = render_blocks_to_markdown(
                converter,
                blocks,
                page_index,
                safe_complex_fallback=True,
                safe_formula_rects=list(prepared.get("safe_formula_rects") or []),
                **render_kwargs,
            )
        else:
            result = converter._render_blocks_to_markdown(
                blocks,
                page_index,
                **render_kwargs,
            )
        if result and reference_page_text:
            result = restore_mixed_reference_tail(result, reference_page_text)
    image_names = [str(x).strip() for x in list(prepared.get("image_names") or []) if str(x).strip()]
    figure_meta_by_asset = prepared.get("figure_meta_by_asset") if isinstance(prepared.get("figure_meta_by_asset"), dict) else None
    pdf_path_raw = str(prepared.get("pdf_path") or "").strip()
    if result and pdf_path_raw:
        try:
            result = converter._postprocess_vision_page_markdown(
                result,
                page=page,
                page_index=page_index,
                pdf_path=Path(pdf_path_raw),
                assets_dir=assets_dir,
                image_names=image_names,
                figure_meta_by_asset=figure_meta_by_asset,
                visual_rects=list(prepared.get("visual_rects") or []),
                is_references_page=is_references_page,
            )
        except Exception:
            pass
    render_elapsed = time.time() - step_start
    print(f"  [Page {page_index+1}] Step 7 (render): {render_elapsed:.2f}s", flush=True)
    total_elapsed = float(prepared.get("prepare_elapsed") or 0.0) + render_elapsed
    print(f"  [Page {page_index+1}] TOTAL: {total_elapsed:.2f}s", flush=True)
    return result


def process_page(
    converter,
    page,
    page_index: int,
    pdf_path: Path,
    assets_dir: Path,
    *,
    allow_llm_enhance: bool = True,
    safe_complex_fallback: bool = False,
) -> str:
    prepared = prepare_page_render_input(
        converter,
        page,
        page_index=page_index,
        pdf_path=pdf_path,
        assets_dir=assets_dir,
        allow_llm_enhance=allow_llm_enhance,
        safe_complex_fallback=safe_complex_fallback,
    )
    return render_prepared_page(
        converter,
        prepared=prepared,
        page=page,
        page_index=page_index,
        assets_dir=assets_dir,
    )
