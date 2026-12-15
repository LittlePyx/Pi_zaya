from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Any

from kb.pdf_page_access import get_pdf_text

from kb.paper_guide_structured_index_runtime import extract_figure_scope_from_text
from kb.retrieval_source_scope import source_path_key
from kb.tokenize import tokenize

_VISUAL_TAGS_LOCK = threading.Lock()
_PANEL_CAPTION_RE = re.compile(
    r"(?:^|[\s;,.（(])(?:\(\s*([a-h])\s*\)|([a-h])\s*\))[\s:：,.-]*([^();；\n]{4,140})",
    flags=re.IGNORECASE,
)
_PANEL_WORD_RE = re.compile(r"^\(\s*([a-h])\s*\)$|^([a-h])\)$", flags=re.IGNORECASE)
_AXIS_OR_DEVICE_RE = re.compile(
    r"\b(?:PSNR|SSIM|RMSE|MSE|SNR|sampling\s+rat(?:e|io)|wavelength|frequency|latency|FPS|"
    r"DMD|SLM|SPAD|APD|PMT|laser|detector|encoder|decoder|attention|transformer|NeRF|3DGS)\b"
    r"|(?:采样率|压缩率|信噪比|波长|帧率|分辨率|光路|探测器|调制器|横轴|纵轴)",
    flags=re.IGNORECASE,
)


def parse_caption_subpanels(text: str) -> dict[str, str]:
    """Extract `(a) description`, `(b) description` mappings from caption or page markdown."""
    out: dict[str, str] = {}
    for match in _PANEL_CAPTION_RE.finditer(str(text or "")):
        letter = (match.group(1) or match.group(2) or "").strip().lower()
        desc = re.sub(r"\s+", " ", str(match.group(3) or "")).strip(" ,;:.。；")
        if letter and desc and letter not in out:
            out[letter] = desc[:140]
    return out


def extract_pdf_page_subpanels(pdf_page: Any, caption_or_markdown: str = "") -> list[dict[str, Any]]:
    """Locate subpanel regions `(a)`, `(b)`, `(c)`, `(d)` on a PDF page with normalized crop/focus boxes."""
    caption_panels = parse_caption_subpanels(caption_or_markdown)
    rect = getattr(pdf_page, "rect", None) if pdf_page is not None else None
    pw = float(getattr(rect, "width", 0.0) or 0.0) if rect is not None else 0.0
    ph = float(getattr(rect, "height", 0.0) or 0.0) if rect is not None else 0.0

    detected_coords: dict[str, tuple[float, float, float, float]] = {}
    if pdf_page is not None and pw > 1.0 and ph > 1.0:
        try:
            words = list(get_pdf_text(pdf_page, "words") or [])
        except Exception:
            words = []
        for item in words:
            if len(item) < 5:
                continue
            x0, y0, x1, y1, w_txt = float(item[0]), float(item[1]), float(item[2]), float(item[3]), str(item[4] or "").strip()
            # Skip bottom/top page margins where footnote/list markers live
            if y0 < ph * 0.04 or y1 > ph * 0.92:
                continue
            m = _PANEL_WORD_RE.match(w_txt)
            if not m:
                continue
            letter = (m.group(1) or m.group(2) or "").lower()
            if letter and letter not in detected_coords:
                detected_coords[letter] = (x0, y0, x1, y1)

    letters = sorted(set(detected_coords.keys()) | set(caption_panels.keys()))
    # Only surface subpanels when there are at least 2 coherent panel letters starting near 'a'
    if len(letters) < 2 or "a" not in letters or "b" not in letters:
        return []
    letters = [ch for ch in ("a", "b", "c", "d", "e", "f") if ch in letters]
    if len(letters) < 2:
        return []

    subpanels: list[dict[str, Any]] = []
    if len(detected_coords) >= 2 and pw > 1.0 and ph > 1.0:
        for letter in letters:
            if letter in detected_coords:
                lx0, ly0, _lx1, _ly1 = detected_coords[letter]
                # Expand from panel label anchor (usually top-left or bottom-left of subpanel) into a generous subpanel viewport
                nx = max(0.02, (lx0 / pw) - 0.03)
                ny = max(0.04, (ly0 / ph) - 0.04)
                nw = min(0.96 - nx, 0.46)
                nh = min(0.92 - ny, 0.36)
                box = {"x": round(nx, 4), "y": round(ny, 4), "w": round(max(0.18, nw), 4), "h": round(max(0.18, nh), 4)}
            else:
                idx = letters.index(letter)
                cols = 2 if len(letters) <= 4 else 3
                col = idx % cols
                row = idx // cols
                w_unit = round(0.90 / cols, 4)
                box = {
                    "x": round(0.05 + col * w_unit, 4),
                    "y": round(0.10 + row * 0.34, 4),
                    "w": round(w_unit - 0.02, 4),
                    "h": 0.30,
                }
            subpanels.append(
                {
                    "label": letter,
                    "description": caption_panels.get(letter, ""),
                    "box": box,
                }
            )
    else:
        # Caption-declared panels (e.g. labels rendered inside raster figure image): provide clean grid focus windows
        cols = 2 if len(letters) <= 4 else 3
        rows_cnt = max(1, (len(letters) + cols - 1) // cols)
        w_unit = 0.90 / cols
        h_unit = min(0.36, 0.68 / rows_cnt)
        for idx, letter in enumerate(letters):
            col = idx % cols
            row = idx // cols
            subpanels.append(
                {
                    "label": letter,
                    "description": caption_panels.get(letter, ""),
                    "box": {
                        "x": round(0.05 + col * w_unit, 4),
                        "y": round(0.10 + row * (h_unit + 0.02), 4),
                        "w": round(w_unit - 0.02, 4),
                        "h": round(h_unit, 4),
                    },
                }
            )
    return subpanels


def extract_visual_keywords(caption: str, analysis: str) -> list[str]:
    surface = f"{caption or ''}\n{analysis or ''}"
    keywords: list[str] = []
    seen: set[str] = set()
    for m in _AXIS_OR_DEVICE_RE.finditer(surface):
        kw = re.sub(r"\s+", " ", m.group(0)).strip()
        low = kw.casefold()
        if kw and low not in seen:
            seen.add(low)
            keywords.append(kw)
    for letter, desc in parse_caption_subpanels(surface).items():
        tag = f"({letter}) {desc[:60]}"
        if tag.casefold() not in seen:
            seen.add(tag.casefold())
            keywords.append(tag)
    return keywords[:24]


def record_visual_figure_tags(
    db_dir: Path | str | None,
    *,
    source_path: str,
    figure_num: int,
    figure_label: str,
    page: int,
    caption: str,
    analysis: str,
) -> dict[str, Any]:
    """Persist structured visual figure tags into `db/visual_figure_tags.json` for local retrieval feedback."""
    if not db_dir or not str(source_path or "").strip() or int(figure_num or 0) <= 0:
        return {}
    root = Path(db_dir)
    if not root.is_dir():
        return {}
    tags_path = root / "visual_figure_tags.json"
    keywords = extract_visual_keywords(caption, analysis)
    subpanels = parse_caption_subpanels(f"{caption}\n{analysis}")
    entry = {
        "source_path": str(source_path).strip(),
        "figure_num": int(figure_num),
        "figure_label": str(figure_label or f"Fig. {figure_num}").strip(),
        "page": int(page or 0),
        "caption": str(caption or "")[:600],
        "analysis_summary": str(analysis or "")[:600],
        "keywords": keywords,
        "subpanels": subpanels,
    }
    norm_src = source_path_key(source_path)
    source_id = hashlib.sha256(norm_src.encode("utf-8")).hexdigest()
    scope = extract_figure_scope_from_text(entry["figure_label"], default_main=True)
    entry_key = f"{source_id}::{scope}:{int(figure_num)}"
    with _VISUAL_TAGS_LOCK:
        try:
            payload = json.loads(tags_path.read_text(encoding="utf-8")) if tags_path.is_file() else {}
        except Exception:
            payload = {}
        items = payload.get("figures") if isinstance(payload, dict) and isinstance(payload.get("figures"), dict) else {}
        legacy_key = f"{Path(norm_src).stem}::fig_{int(figure_num)}"
        legacy = items.get(legacy_key)
        if (isinstance(legacy, dict) and source_path_key(legacy.get("source_path")) == norm_src
                and extract_figure_scope_from_text(legacy.get("figure_label"), default_main=True) == scope):
            del items[legacy_key]
        items[entry_key] = entry
        try:
            tags_path.write_text(
                json.dumps({"schema_version": 1, "figures": items}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass
    return entry


def lookup_visual_figure_hits_for_query(
    db_dir: Path | str | None,
    *,
    prompt: str,
    scoped_source_path: str = "",
    allowed_source_paths: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Return matching cached visual-figure entries so figure/panel queries retrieve exact inspected figures."""
    if not db_dir:
        return []
    tags_path = Path(db_dir) / "visual_figure_tags.json"
    if not tags_path.is_file():
        return []
    q = str(prompt or "").strip()
    if not q:
        return []
    q_tokens = {t.lower() for t in tokenize(q) if len(t) >= 2}
    if not q_tokens:
        return []
    panel_m = re.search(r"(?i)(?:\bpanel\s+|\bfig(?:ure)?\.?\s*\d+\s*\(?|子图\s*\(?)([a-f])\b", q)
    target_panel = panel_m.group(1).lower() if panel_m else ""
    scoped_key = source_path_key(scoped_source_path)
    allowed = {source_path_key(p) for p in allowed_source_paths} if allowed_source_paths is not None else None
    numbers = set(re.findall(r"(?:\bfig(?:ure)?\.?|图)\s*S?\s*(\d{1,4})(?!\d)", q, re.I))
    figure_scope = extract_figure_scope_from_text(q)
    if numbers and not figure_scope:
        figure_scope = "supplementary" if re.search(r"(?:图|\bfig(?:ure)?\.?)\s*S\s*\d", q, re.I) else "main"

    try:
        payload = json.loads(tags_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    figures = payload.get("figures") if isinstance(payload, dict) and isinstance(payload.get("figures"), dict) else {}
    scored: list[tuple[float, dict[str, Any]]] = []
    for item in figures.values():
        if not isinstance(item, dict):
            continue
        src = source_path_key(item.get("source_path"))
        if not src or (scoped_key and scoped_key != src) or (allowed is not None and src not in allowed):
            continue
        if numbers and str(item.get("figure_num")) not in numbers:
            continue
        if figure_scope and extract_figure_scope_from_text(item.get("figure_label"), default_main=True) != figure_scope:
            continue
        surface = " ".join(
            [
                str(item.get("figure_label") or ""),
                str(item.get("caption") or ""),
                " ".join(str(k) for k in (item.get("keywords") or [])),
                " ".join(f"({k}) {v}" for k, v in (item.get("subpanels") or {}).items()),
            ]
        )
        toks = {t.lower() for t in tokenize(surface) if len(t) >= 2}
        overlap = len(q_tokens & toks)
        if overlap <= 0:
            continue
        sc = 2.5 * overlap
        if target_panel and target_panel in (item.get("subpanels") or {}):
            sc += 5.0
        scored.append((sc, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _sc, item in scored[:3]]
