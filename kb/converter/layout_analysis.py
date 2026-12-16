from __future__ import annotations

import re
from typing import Optional, List, Tuple, Set
from collections import Counter

from kb.pdf_page_access import get_pdf_text

try:
    import fitz
except ImportError:
    fitz = None

from .clipped_paths import visible_paths
from .text_utils import _normalize_text
from .geometry_utils import _bbox_width, _rect_area, _rect_intersection_area, _overlap_1d, _union_rect


def detect_body_font_size(doc, *, page_dicts=None) -> float:
    sizes: list[float] = []
    dict_iter = page_dicts if page_dicts is not None else (get_pdf_text(page, "dict") for page in doc)
    for d in dict_iter:
        if not isinstance(d, dict):
            continue
        for b in d.get("blocks", []):
            for l in b.get("lines", []) or []:
                for s in l.get("spans", []) or []:
                    try:
                        sizes.append(round(float(s.get("size", 0.0)), 1))
                    except Exception:
                        continue
    if not sizes:
        return 10.0
    return float(Counter(sizes).most_common(1)[0][0])


def build_repeated_noise_texts(doc) -> set[str]:
    return scan_document_lines(doc)[0]


def scan_document_lines(doc) -> tuple[set[str], frozenset[str]]:
    """Collect repeated headers and exact spellings during the same bounded pre-scan."""
    line_counts: Counter[str] = Counter()
    spellings: set[str] = set()
    total_pages = len(doc)
    sample_pages = range(total_pages)
    if total_pages > 20:
        # Sample first 3, last 3, and some middle
        sample_pages = list(range(3)) + list(range(total_pages - 3, total_pages)) + list(range(10, 15))
        sample_pages = sorted(list(set(p for p in sample_pages if 0 <= p < total_pages)))

    for i in sample_pages:
        page = doc[i]
        text = get_pdf_text(page, "text")
        # Normalize lines
        seen_on_page = set()
        for line in text.splitlines():
            t = _normalize_text(line).strip()
            if len(t) < 4:
                continue
            spellings.update(re.findall(r"(?<![\w/-])[A-Za-z]{2,}(?:-[A-Za-z]{2,}){0,3}(?![\w/-])", t))
            # Avoid aggressive filtering of short numbers (page numbers are handled by easy regex anyway)
            # but usually headers are longer.
            key = t
            if key in seen_on_page:
                continue
            seen_on_page.add(key)
            line_counts[key] += 1

    # Threshold: appears on > 60% of sampled pages?
    limit = max(2, int(len(sample_pages) * 0.6))
    noise = {line for line, count in line_counts.items() if count >= limit}
    return noise, frozenset(spellings)


def _is_frontmatter_noise_line(text: str) -> bool:
    t = _normalize_text(text)
    if not t:
        return True
    front_pat = [
        r"^Latest updates:\s*",
        r"^PDF Download\b",
        r"^Total Citations\b",
        r"^Total Downloads\b",
        r"^Published:\b",
        r"^Citation in BibTeX format\b",
        r"^Open Access Support provided by:\b",
        r"^RESEARCH-ARTICLE\b",
    ]
    return any(re.match(p, t, flags=re.IGNORECASE) for p in front_pat)


def _page_text_char_count(page) -> int:
    try:
        return len(str(get_pdf_text(page, "text") or "").strip())
    except Exception:
        return 0


def _looks_like_full_page_scan_image_rect(
    rect: "fitz.Rect",
    *,
    page_w: float,
    page_h: float,
    text_chars: int,
) -> bool:
    page_area = max(1.0, float(page_w) * float(page_h))
    area = max(0.0, float(rect.width) * float(rect.height))
    if int(text_chars or 0) < 80:
        return False
    if area / page_area < 0.86:
        return False
    if float(rect.width) < float(page_w) * 0.88 or float(rect.height) < float(page_h) * 0.88:
        return False
    edge_tol_x = max(4.0, float(page_w) * 0.035)
    edge_tol_y = max(4.0, float(page_h) * 0.035)
    touches_x = float(rect.x0) <= edge_tol_x and float(rect.x1) >= float(page_w) - edge_tol_x
    touches_y = float(rect.y0) <= edge_tol_y and float(rect.y1) >= float(page_h) - edge_tol_y
    return bool(touches_x and touches_y)


def _looks_like_running_header_image_rect(
    rect: "fitz.Rect",
    *,
    page_w: float,
    page_h: float,
) -> bool:
    """Detect journal mastheads/top brand strips that are embedded as images."""
    if page_w <= 0.0 or page_h <= 0.0:
        return False
    width = float(rect.width)
    height = float(rect.height)
    if width <= 0.0 or height <= 0.0:
        return False
    aspect = width / max(1.0, height)
    if float(rect.y0) > page_h * 0.13:
        return False
    if height > page_h * 0.05:
        return False
    if width < page_w * 0.48:
        return False
    if aspect < 8.0:
        return False
    return True


def page_has_full_page_image_layer(page, *, page_text: str | None = None) -> bool:
    if fitz is None or page is None:
        return False
    try:
        page_w = float(page.rect.width)
        page_h = float(page.rect.height)
    except Exception:
        return False
    text_chars = len(str(page_text).strip()) if page_text is not None else _page_text_char_count(page)
    try:
        image_info = page.get_image_info() or []
    except Exception:
        return False
    for info in image_info:
        if "bbox" not in info:
            continue
        try:
            rect = fitz.Rect(info["bbox"])
        except Exception:
            continue
        if _looks_like_full_page_scan_image_rect(rect, page_w=page_w, page_h=page_h, text_chars=text_chars):
            return True
    return False


def _collect_image_rects(page, *, page_text: str | None = None) -> list["fitz.Rect"]:
    if fitz is None:
        return []
    out: list[fitz.Rect] = []
    try:
        page_w = float(page.rect.width)
        page_h = float(page.rect.height)
    except Exception:
        page_w = page_h = 0.0
    text_chars: int | None = None
    try:
        image_info = page.get_image_info() or []
    except Exception:
        return []
    for info in image_info:
        if "bbox" not in info:
            continue
        try:
            r = fitz.Rect(info["bbox"])
        except Exception:
            continue
        if r.width <= 1.0 or r.height <= 1.0:
            continue
        if page_w > 0.0 and page_h > 0.0:
            if text_chars is None:
                text_chars = len(str(page_text).strip()) if page_text is not None else _page_text_char_count(page)
            if _looks_like_full_page_scan_image_rect(r, page_w=page_w, page_h=page_h, text_chars=int(text_chars or 0)):
                continue
            if _looks_like_running_header_image_rect(r, page_w=page_w, page_h=page_h):
                continue
        out.append(r)
    return out


def _merge_nearby_visual_rects(rects: list["fitz.Rect"], *, page_w: float, page_h: float) -> list["fitz.Rect"]:
    if fitz is None or (not rects):
        return rects
    page_area = max(1.0, float(page_w) * float(page_h))
    merged = [fitz.Rect(r) for r in rects]
    changed = True
    while changed:
        changed = False
        out: list[fitz.Rect] = []
        used = [False] * len(merged)
        for i, a in enumerate(merged):
            if used[i]:
                continue
            cur = fitz.Rect(a)
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                b = merged[j]
                x_gap = max(0.0, max(float(cur.x0), float(b.x0)) - min(float(cur.x1), float(b.x1)))
                y_gap = max(0.0, max(float(cur.y0), float(b.y0)) - min(float(cur.y1), float(b.y1)))
                x_ov = _overlap_1d(float(cur.x0), float(cur.x1), float(b.x0), float(b.x1))
                y_ov = _overlap_1d(float(cur.y0), float(cur.y1), float(b.y0), float(b.y1))
                y_min = max(1.0, min(float(cur.height), float(b.height)))
                x_min = max(1.0, min(float(cur.width), float(b.width)))
                close_h = (y_ov / y_min >= 0.45) and (x_gap <= page_w * 0.035)
                close_v = (x_ov / x_min >= 0.45) and (y_gap <= page_h * 0.028)
                touching = _rect_intersection_area(cur, b) > 0.0
                union = fitz.Rect(
                    min(float(cur.x0), float(b.x0)),
                    min(float(cur.y0), float(b.y0)),
                    max(float(cur.x1), float(b.x1)),
                    max(float(cur.y1), float(b.y1)),
                )
                union_area = max(0.0, float(union.width) * float(union.height))
                area_a = max(0.0, float(cur.width) * float(cur.height))
                area_b = max(0.0, float(b.width) * float(b.height))
                inter_area = _rect_intersection_area(cur, b)
                fill_ratio = (area_a + area_b - max(0.0, inter_area)) / max(1.0, union_area)
                top_banner_a = (
                    float(cur.y0) <= page_h * 0.14
                    and float(cur.width) >= page_w * 0.50
                    and float(cur.height) <= page_h * 0.08
                )
                top_banner_b = (
                    float(b.y0) <= page_h * 0.14
                    and float(b.width) >= page_w * 0.50
                    and float(b.height) <= page_h * 0.08
                )
                if top_banner_a or top_banner_b:
                    banner = cur if top_banner_a else b
                    other = b if top_banner_a else cur
                    gap_below = max(0.0, float(other.y0) - float(banner.y1))
                    if (
                        gap_below >= max(10.0, page_h * 0.012)
                        and float(other.height) >= float(banner.height) * 2.2
                    ):
                        # Running journal banners / top logos can sit directly above a real figure.
                        # Keep them separate so the figure crop does not absorb the page header.
                        continue
                # Multi-panel figures are often stacked (a)(b)/(c) with a moderate y-gap.
                # Keep this merge conservative to avoid collapsing unrelated figures.
                stacked_panel = (
                    (x_ov / x_min >= 0.62)
                    and (y_gap <= min(page_h * 0.055, 48.0))
                    and (min(area_a, area_b) >= page_area * 0.006)
                    and (union_area <= page_area * 0.62)
                    and (fill_ratio >= 0.58)
                )
                if close_h or close_v or touching or stacked_panel:
                    cur = fitz.Rect(
                        min(float(cur.x0), float(b.x0)),
                        min(float(cur.y0), float(b.y0)),
                        max(float(cur.x1), float(b.x1)),
                        max(float(cur.y1), float(b.y1)),
                    )
                    used[j] = True
                    changed = True
            out.append(cur)
        merged = out
    return merged


def _collect_visual_rects(
    page,
    *,
    image_rects: Optional[list["fitz.Rect"]] = None,
    page_text: str | None = None,
) -> list["fitz.Rect"]:
    """
    Collect visual regions that may represent figures/charts:
    - embedded image bboxes
    - large vector drawing bboxes (for plots not embedded as images)
    """
    if fitz is None:
        return []

    page_w = float(page.rect.width)
    page_h = float(page.rect.height)
    page_area = max(1.0, page_w * page_h)
    out: list[fitz.Rect] = []

    out.extend(
        [
            fitz.Rect(r)
            for r in (
                image_rects
                if image_rects is not None
                else _collect_image_rects(page, page_text=page_text)
            )
        ]
    )

    # Vector charts/diagrams may not appear in get_image_info().
    try:
        for d in visible_paths(page):
            r0 = d.get("rect")
            if not r0:
                continue
            try:
                r = fitz.Rect(r0)
            except Exception:
                continue
            area = max(0.0, float(r.width) * float(r.height))
            if area < page_area * 0.003:
                continue
            if area > page_area * 0.92:
                continue
            # Some papers place an opaque white rectangle behind a vector
            # figure. Its bbox can span the whole column and overlap adjacent
            # body text, while the actual plotted paths have tighter drawing
            # rectangles of their own. Treat only a single near-white filled
            # rectangle as background; retain the real vector paths.
            items = list(d.get("items") or [])
            fill = d.get("fill")
            stroke = d.get("color")
            near_white_fill = bool(
                isinstance(fill, (tuple, list))
                and len(fill) >= 3
                and all(float(channel) >= 0.97 for channel in fill[:3])
            )
            no_visible_stroke = bool(
                stroke is None
                or (
                    isinstance(stroke, (tuple, list))
                    and len(stroke) >= 3
                    and all(float(channel) >= 0.97 for channel in stroke[:3])
                )
            )
            single_rect_fill = bool(
                len(items) == 1
                and isinstance(items[0], (tuple, list))
                and items[0]
                and str(items[0][0]).lower() == "re"
            )
            if (
                single_rect_fill
                and near_white_fill
                and no_visible_stroke
                and area >= page_area * 0.02
            ):
                continue
            if float(r.width) < page_w * 0.12 or float(r.height) < page_h * 0.05:
                continue
            # Skip decorative rules.
            if float(r.height) < page_h * 0.02 and float(r.width) > page_w * 0.7:
                continue
            out.append(r)
    except Exception:
        pass

    # De-duplicate near-identical rectangles.
    seen: set[tuple[int, int, int, int]] = set()
    uniq: list[fitz.Rect] = []
    for r in out:
        key = (
            int(round(float(r.x0) * 2)),
            int(round(float(r.y0) * 2)),
            int(round(float(r.x1) * 2)),
            int(round(float(r.y1) * 2)),
        )
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    merged = _merge_nearby_visual_rects(uniq, page_w=page_w, page_h=page_h)
    # Stabilize figure numbering/order across runs: strict top-to-bottom, then left-to-right.
    # `get_image_info()` ordering can vary by PDF internals and cause fig_1/fig_2 swaps.
    # Do not quantize y0 here: small y differences in two-column layouts can invert left/right order.
    try:
        merged.sort(key=lambda r: (float(r.y0), float(r.x0), float(r.y1), float(r.x1)))
    except Exception:
        pass
    return merged


def _pick_render_scale(page_rect: "fitz.Rect", crop_rect: "fitz.Rect", *, base_scale: float, min_scale: float = 1.35) -> float:
    page_area = max(1.0, float(page_rect.width) * float(page_rect.height))
    crop_area = max(1.0, float(crop_rect.width) * float(crop_rect.height))
    ratio = crop_area / page_area
    scale = float(base_scale)
    if ratio >= 0.58:
        scale = float(base_scale) * 0.62
    elif ratio >= 0.38:
        scale = float(base_scale) * 0.74
    elif ratio >= 0.22:
        scale = float(base_scale) * 0.86
    return max(float(min_scale), min(float(base_scale), float(scale)))


def _pick_column_range(rect: fitz.Rect, page_width: float) -> tuple[float, float]:
    mid = page_width / 2.0
    if rect.width >= page_width * 0.55:
        return (0.0, page_width)
    return (0.0, mid) if rect.x0 < mid else (mid, page_width)


def _detect_column_split_x(blocks: list, page_width: float) -> Optional[float]:
    """
    Detect the x-position separating left/right columns.
    Returns None for likely single-column layouts.
    Uses generic 'blocks' which can be TextBlock objects or objects with .bbox.
    """
    if not blocks:
        return None

    def _is_substantial_column_block(block) -> bool:
        try:
            x0, y0, x1, y1 = [float(v) for v in block.bbox]
        except Exception:
            return False
        width = max(0.0, x1 - x0)
        height = max(0.0, y1 - y0)
        if width < page_width * 0.18 or width >= page_width * 0.62:
            return False
        if height < 36.0:
            return False
        try:
            txt = str(getattr(block, "text", "") or "")
        except Exception:
            txt = ""
        if txt and len(re.sub(r"\s+", " ", txt).strip()) < 40:
            return False
        return True

    # Assuming blocks have .bbox
    candidates = [
        (float(b.bbox[0]) + float(b.bbox[2])) / 2.0
        for b in blocks
        if _bbox_width(b.bbox) < page_width * 0.62
    ]
    if len(candidates) < 2:
        return None
    # Body paragraphs provide a steadier gutter than centered formulas,
    # equation numbers and figure labels. Use them only when both columns
    # have substantial evidence; retain the sparse-layout fallback below.
    bodies = [b for b in blocks if _is_substantial_column_block(b)]
    body_centers = sorted((float(b.bbox[0]) + float(b.bbox[2])) / 2.0 for b in bodies)
    if len(body_centers) >= 4:
        gaps = [(body_centers[i + 1] - body_centers[i], i)
                for i in range(1, len(body_centers) - 2)]
        gap, index = max(gaps, default=(0.0, 0))
        if gap >= page_width * 0.16:
            mid = (body_centers[index] + body_centers[index + 1]) / 2.0
            if page_width * 0.22 <= mid <= page_width * 0.78:
                return float(mid)
    # A short centred footer can be the only object between two large
    # paragraphs. Using its centre as a candidate puts the split *inside*
    # a column. Use the actual clear gap when tall body blocks overlap.
    wide = [b.bbox for b in bodies if _bbox_width(b.bbox) >= page_width * 0.27
            and not getattr(b, "is_caption", False)]
    left = [r for r in wide if r[2] <= page_width * 0.53]
    right = [r for r in wide if r[0] >= page_width * 0.47]
    # One column may be a single paragraph, while the other is split
    # into many font runs. The centre-gap vote above needs two per side.
    if min(len(left), len(right)) == 1 and len(left) + len(right) == len(wide):
        west, east = max(r[2] for r in left), min(r[0] for r in right)
        if (page_width * 0.005 <= east - west <= page_width * 0.12
                and any(min(a[3], r[3]) - max(a[1], r[1]) >= 48 for a in left for r in right)):
            return float(west + east) / 2
    centers = sorted(candidates)

    best_gap = 0.0
    best_mid = None
    lo = page_width * 0.22
    hi = page_width * 0.78
    for i in range(len(centers) - 1):
        a, b = centers[i], centers[i + 1]
        mid = (a + b) / 2.0
        if mid < lo or mid > hi:
            continue
        gap = float(b - a)
        if gap > best_gap:
            best_gap = gap
            best_mid = mid

    if best_mid is None or best_gap < page_width * 0.08:
        return None

    left_n = sum(1 for c in centers if c < best_mid)
    right_n = len(centers) - left_n
    if left_n < 1 or right_n < 1:
        return None

    substantial_left = 0
    substantial_right = 0
    for block in bodies:
        cx = (float(block.bbox[0]) + float(block.bbox[2])) / 2.0
        if cx < best_mid:
            substantial_left += 1
        else:
            substantial_right += 1

    if len(candidates) < 4:
        if substantial_left < 1 or substantial_right < 1:
            return None
        if best_gap < page_width * 0.16:
            return None
        return float(best_mid)

    if left_n < 2 or right_n < 2:
        if substantial_left < 1 or substantial_right < 1:
            return None
        if best_gap < page_width * 0.10:
            return None
    return float(best_mid)


def sort_blocks_reading_order(blocks: list, page_width: float) -> list:
    if not blocks:
        return []

    col_split = _detect_column_split_x(blocks, page_width=page_width)
    if col_split is None:
        return sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0]))

    spanning_threshold = page_width * 0.62
    cross_margin = max(8.0, page_width * 0.015)
    by_y = sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0]))

    out: list = []
    segment: list = []

    def _is_effectively_spanning_block(block) -> bool:
        x0, _, x1, _ = [float(v) for v in block.bbox]
        width = max(0.0, x1 - x0)
        if width >= spanning_threshold:
            return True
        left_w = max(0.0, min(float(col_split), x1) - x0)
        right_w = max(0.0, x1 - max(float(col_split), x0))
        if left_w <= 0.0 or right_w <= 0.0:
            return False
        if min(left_w, right_w) < max(14.0, page_width * 0.03):
            return False
        if (min(left_w, right_w) / max(1.0, width)) < 0.18:
            return False
        return x0 < (col_split - cross_margin) and x1 > (col_split + cross_margin)

    def flush_segment():
        nonlocal segment
        if not segment:
            return

        # Some first pages have title/front matter above the body, with an abstract
        # block in the upper right column and the introduction starting below it in
        # two-column flow. Keep such top-only blocks in visual y order before falling
        # back to left-column-then-right-column reading.
        remaining = list(segment)
        vertical_gap = max(6.0, page_width * 0.012)

        def _column_parts(items: list) -> tuple[list, list]:
            left_items = [
                b
                for b in items
                if ((float(b.bbox[0]) + float(b.bbox[2])) / 2.0) < col_split
            ]
            right_items = [
                b
                for b in items
                if ((float(b.bbox[0]) + float(b.bbox[2])) / 2.0) >= col_split
            ]
            return left_items, right_items

        def _starts_after(block, items: list) -> bool:
            if not items:
                return False
            other_top = min(float(b.bbox[1]) for b in items)
            return float(block.bbox[3]) <= other_top - vertical_gap

        while True:
            left, right = _column_parts(remaining)
            if not left or not right:
                break
            first = min(remaining, key=lambda b: (float(b.bbox[1]), float(b.bbox[0])))
            first_is_left = ((float(first.bbox[0]) + float(first.bbox[2])) / 2.0) < col_split
            other = right if first_is_left else left
            if not _starts_after(first, other):
                break
            out.append(first)
            remaining.remove(first)

        left, right = _column_parts(remaining)
        left.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
        right.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
        out.extend(left)
        out.extend(right)
        segment = []

    for b in by_y:
        if _is_effectively_spanning_block(b):
            flush_segment()
            out.append(b)
        else:
            segment.append(b)

    flush_segment()
    return out
