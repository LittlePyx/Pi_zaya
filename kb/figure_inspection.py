from __future__ import annotations

import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import threading
from typing import Any
import unicodedata
from urllib.parse import quote

from kb.pdf_page_access import get_pdf_text, search_pdf_text

from kb.config import Settings
from kb.turn_performance import measure_phase
from kb.figure_vector_labels import vector_label_payload, with_label_context
from kb.figure_subpanels_and_visual_tags import (
    extract_pdf_page_subpanels,
    extract_visual_keywords,
    lookup_visual_figure_hits_for_query,
    parse_caption_subpanels,
    record_visual_figure_tags,
)
from kb.library_figure_runtime import _collect_doc_figure_assets, _figure_display_label
from kb.llm import DeepSeekChat
from kb.pdf_passage_geometry import is_table_row, passage_geometry
from kb.paper_guide_structured_index_runtime import (
    extract_figure_scope_from_text,
    figure_key_for_scope,
    normalize_figure_scope,
)
from kb.path_safety import (
    ROOT_RELATIVE_FILE_ID_PREFIX,
    clean_file_source_path_input,
    resolve_existing_file_under_roots,
    resolve_root_relative_file_id,
    resolve_verified_image_file_under_roots,
    resolved_path,
    root_relative_file_id,
    unique_resolved_roots,
)

_FIGURE_NUM_RE = re.compile(
    r"(?i)(?:\b(?:extended\s+data|supplementary|supp\.?)\s+)?\bfig(?:ure)?\.?\s*s?(\d{1,3})\b"
    r"|图\s*(\d{1,3})"
)
_VISUAL_QUERY_RE = re.compile(
    r"(?i)(?:光路|结构|示意图|子图|面板|曲线|横轴|纵轴|坐标|趋势|颜色|箭头|图中|图里|展示|包含哪些|"
    r"\bpanel\b|\bsubpanel\b|\bschematic\b|\bdiagram\b|\blayout\b|\bcurve\b|\baxis\b|\baxes\b|\bplot\b|\btrend\b|\bwalk\s+through\b)"
)

_INDEX_CACHE_LOCK = threading.Lock()
_INDEX_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_VISION_CACHE_LOCK = threading.Lock()
_VISION_CACHE: dict[str, dict[str, Any]] = {}
_PDF_PAGE_CACHE_LOCK = threading.Lock()
_PDF_PAGE_CACHE: dict[tuple[str, float, int, int], bytes] = {}
_PDF_PAGE_CACHE_MAX = 24


def extract_explicit_figure_number(text: str) -> int:
    m = _FIGURE_NUM_RE.search(str(text or ""))
    if not m:
        return 0
    raw = m.group(1) or m.group(2) or "0"
    try:
        val = int(raw)
    except Exception:
        return 0
    return val if val > 0 else 0


def _resolve_markdown_under_roots(source_path: str, asset_roots: list[Path]) -> Path | None:
    raw = str(source_path or "").strip()
    if not raw:
        return None
    roots = unique_resolved_roots(asset_roots)
    if not roots:
        return None

    cand: Path | None = None
    if raw.replace("\\", "/").startswith(ROOT_RELATIVE_FILE_ID_PREFIX):
        cand = resolve_root_relative_file_id(raw, roots)
    if cand is None:
        cleaned = clean_file_source_path_input(raw)
        cand = resolve_existing_file_under_roots(cleaned, roots)
        if cand is None and cleaned:
            rel_name = Path(cleaned.replace("\\", "/")).name
            rel_stem = Path(rel_name).stem
            for suffix in (".en", ".zh"):
                if rel_stem.lower().endswith(suffix):
                    rel_stem = rel_stem[: -len(suffix)]
            for root in roots:
                direct_dir = root / rel_stem
                if direct_dir.is_dir():
                    en_files = sorted(direct_dir.glob("*.en.md")) or sorted(direct_dir.glob("*.md"))
                    if en_files:
                        cand = resolve_existing_file_under_roots(en_files[0], roots)
                        if cand is not None:
                            break
    if cand is None:
        return None
    if cand.suffix.lower() == ".md":
        return cand
    if cand.parent.is_dir():
        md_siblings = sorted(cand.parent.glob("*.en.md")) or sorted(cand.parent.glob("*.md"))
        if md_siblings:
            return resolve_existing_file_under_roots(md_siblings[0], roots)
    return None


def _load_figure_entries(md_path: Path) -> list[dict[str, Any]]:
    idx_path = md_path.parent / "assets" / "figure_index.json"
    try:
        md_mtime = float(md_path.stat().st_mtime)
    except Exception:
        md_mtime = 0.0
    try:
        idx_mtime = float(idx_path.stat().st_mtime) if idx_path.is_file() else -1.0
    except Exception:
        idx_mtime = -1.0
    combined_mtime = max(md_mtime, idx_mtime)
    cache_key = str(md_path.resolve())
    with _INDEX_CACHE_LOCK:
        cached = _INDEX_CACHE.get(cache_key)
        if cached and cached[0] == combined_mtime:
            return [dict(item) for item in cached[1]]

    md_assets = _collect_doc_figure_assets(md_path, extract_figure_number=extract_explicit_figure_number)
    md_asset_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for item in md_assets:
        if not isinstance(item, dict) or not str(item.get("path") or "").strip():
            continue
        num0 = int(item.get("number") or 0)
        scope0 = normalize_figure_scope(item.get("figure_scope") or "main")
        if num0 > 0 and (scope0, num0) not in md_asset_by_key:
            md_asset_by_key[(scope0, num0)] = item

    out: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()
    if idx_path.is_file():
        try:
            payload = json.loads(idx_path.read_text(encoding="utf-8"))
            rows = payload.get("figures") if isinstance(payload, dict) else payload
            if isinstance(rows, list):
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    num = int(row.get("paper_figure_number") or row.get("fig_no") or 0)
                    caption = str(row.get("caption") or row.get("locate_anchor") or "").strip()
                    if num <= 0 and caption:
                        num = extract_explicit_figure_number(caption)
                    scope = normalize_figure_scope(
                        row.get("figure_scope") or extract_figure_scope_from_text(caption, default_main=bool(num))
                    )
                    asset_name = str(row.get("asset_name") or row.get("asset_name_raw") or "").strip()
                    asset_path_str = ""
                    if asset_name:
                        cand_file = (md_path.parent / "assets" / asset_name).resolve(strict=False)
                        if cand_file.is_file():
                            asset_path_str = str(cand_file)
                    if not asset_path_str and num > 0:
                        matched_md_asset = md_asset_by_key.get((scope, num))
                        if matched_md_asset:
                            asset_path_str = str(matched_md_asset.get("path") or "").strip()
                            if not caption:
                                caption = str(matched_md_asset.get("label") or "").strip()
                    if not asset_path_str:
                        continue
                    block_ids = {
                        str(x).strip()
                        for x in [
                            row.get("figure_block_id"),
                            row.get("caption_block_id"),
                            *(row.get("block_ids") or []),
                        ]
                        if str(x or "").strip()
                    }
                    anchor_ids = {
                        str(x).strip()
                        for x in [row.get("anchor_id"), row.get("caption_anchor_id")]
                        if str(x or "").strip()
                    }
                    entry_key = (scope, num, asset_path_str)
                    if entry_key in seen_keys:
                        continue
                    seen_keys.add(entry_key)
                    out.append(
                        {
                            "asset_path": asset_path_str,
                            "bbox": row.get("bbox"),
                            "crop_bbox": row.get("crop_bbox"),
                            "caption_bbox": row.get("caption_bbox"),
                            "figure_num": num,
                            "figure_scope": scope,
                            "figure_key": str(row.get("figure_key") or figure_key_for_scope(scope, num)),
                            "page": int(row.get("page") or 0),
                            "caption": caption,
                            "heading_path": str(row.get("heading_path") or "").strip(),
                            "block_ids": sorted(block_ids),
                            "anchor_ids": sorted(anchor_ids),
                            "binding_confidence": float(row.get("binding_confidence") or 0.85),
                        }
                    )
        except Exception:
            pass

    for item in md_assets:
        if not isinstance(item, dict):
            continue
        ap = str(item.get("path") or "").strip()
        if not ap:
            continue
        num0 = int(item.get("number") or 0)
        scope0 = normalize_figure_scope(item.get("figure_scope") or "main")
        if any(e["figure_num"] == num0 and e["figure_scope"] == scope0 for e in out if num0 > 0):
            continue
        out.append(
            {
                "asset_path": ap,
                "figure_num": num0,
                "figure_scope": scope0,
                "figure_key": str(item.get("figure_key") or ""),
                "page": 0,
                "caption": str(item.get("label") or "").strip(),
                "heading_path": "",
                "block_ids": [],
                "anchor_ids": [],
                "binding_confidence": 0.7,
            }
        )

    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE[cache_key] = (combined_mtime, [dict(item) for item in out])
    return out


def _asset_url_for_image(img_path: Path, asset_roots: list[Path]) -> str:
    rel_id = root_relative_file_id(img_path, asset_roots)
    target = rel_id or str(img_path)
    try:
        st = img_path.stat()
        ver = f"{int(st.st_mtime)}-{int(st.st_size)}"
    except Exception:
        ver = ""
    ver_q = f"&v={quote(ver, safe='')}" if ver else ""
    return f"/api/references/asset?path={quote(target, safe='')}{ver_q}"


def resolve_figure_for_citation(
    *,
    source_path: str,
    asset_roots: list[Path],
    block_id: str = "",
    anchor_id: str = "",
    heading_path: str = "",
    evidence_quote: str = "",
    figure_num: int = 0,
    figure_scope: str = "",
    page: int = 0,
    vision_available: bool = False,
) -> dict[str, Any]:
    roots = unique_resolved_roots(asset_roots)
    md_path = _resolve_markdown_under_roots(source_path, roots)
    if md_path is None:
        return {"matched": False}
    entries = _load_figure_entries(md_path)
    if not entries:
        return {"matched": False}

    bid = str(block_id or "").strip()
    aid = str(anchor_id or "").strip()
    h_text = str(heading_path or "").strip()
    q_head = str(evidence_quote or "").strip()[:180]

    target_num = int(figure_num or 0)
    target_scope = normalize_figure_scope(figure_scope) if figure_scope else ""
    if target_num <= 0:
        h_tail = h_text.split("/")[-1].strip() if h_text else ""
        target_num = extract_explicit_figure_number(h_tail)
        if target_num > 0:
            target_scope = extract_figure_scope_from_text(h_tail, default_main=True)
        elif re.match(r"^\s*\*?\s*(?:(?:extended\s+data|supplementary|supp\.?)\s+)?(?:fig(?:ure)?\.?|图)\s*s?\d", q_head, flags=re.I):
            target_num = extract_explicit_figure_number(q_head)
            target_scope = extract_figure_scope_from_text(q_head, default_main=True)

    best_entry: dict[str, Any] | None = None
    best_score = 0.0
    for entry in entries:
        sc = 0.0
        e_bids = set(entry.get("block_ids") or [])
        e_aids = set(entry.get("anchor_ids") or [])
        e_num = int(entry.get("figure_num") or 0)
        e_scope = normalize_figure_scope(entry.get("figure_scope") or "main")
        e_page = int(entry.get("page") or 0)

        if bid and bid in e_bids:
            sc += 100.0
        if aid and aid in e_aids:
            sc += 95.0
        if target_num > 0 and e_num == target_num:
            if not target_scope or e_scope == target_scope:
                sc += 75.0
            else:
                sc -= 20.0
        elif target_num > 0 and e_num > 0 and e_num != target_num:
            sc -= 30.0
        if sc <= 0.0:
            continue
        if page > 0 and e_page > 0 and page == e_page:
            sc += 8.0
        sc += float(entry.get("binding_confidence") or 0.0)
        if sc > best_score:
            best_score = sc
            best_entry = entry

    if best_entry is None:
        return {"matched": False}

    raw_asset = resolved_path(best_entry.get("asset_path"))
    verified = resolve_verified_image_file_under_roots(raw_asset, roots)
    if verified is None:
        return {"matched": False}
    img_path, _mime = verified
    e_num = int(best_entry.get("figure_num") or target_num or 0)
    e_scope = normalize_figure_scope(best_entry.get("figure_scope") or target_scope or "main")
    display_label = _figure_display_label(e_scope, e_num) if e_num > 0 else img_path.name
    return {
        "matched": True,
        "figure_num": e_num,
        "figure_scope": e_scope,
        "figure_label": display_label,
        "page": int(best_entry.get("page") or page or 0),
        "caption": str(best_entry.get("caption") or "").strip(),
        "asset_url": _asset_url_for_image(img_path, roots),
        "source_path": root_relative_file_id(md_path, roots) or str(md_path),
        "source_name": md_path.parent.name,
        "vision_available": bool(vision_available),
        "_resolved_img_path": str(img_path),
        "_bbox": best_entry.get("bbox"),
        "_crop_bbox": best_entry.get("crop_bbox"),
        "_caption_bbox": best_entry.get("caption_bbox"),
        "_resolved_md_path": str(md_path),
    }


def _encode_image_data_url(img_path: Path, *, max_side: int = 1920) -> str:
    raw_bytes = img_path.read_bytes()
    mime = "image/png"
    try:
        from PIL import Image

        with Image.open(BytesIO(raw_bytes)) as im:
            w, h = im.size
            if max(w, h) > max_side:
                scale = max_side / float(max(w, h))
                resized = im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
                buf = BytesIO()
                resized.save(buf, format="PNG")
                raw_bytes = buf.getvalue()
    except Exception:
        pass
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


@measure_phase("visual")
def inspect_figure_with_vision(
    *,
    settings: Settings,
    source_path: str,
    asset_roots: list[Path],
    figure_num: int = 0,
    figure_scope: str = "",
    block_id: str = "",
    anchor_id: str = "",
    heading_path: str = "",
    evidence_quote: str = "",
    question: str = "",
    locale: str = "zh",
) -> dict[str, Any]:
    vision_ready = bool(settings.vision_api_key or settings.text_api_key)
    resolved = resolve_figure_for_citation(
        source_path=source_path,
        asset_roots=asset_roots,
        block_id=block_id,
        anchor_id=anchor_id,
        heading_path=heading_path,
        evidence_quote=evidence_quote,
        figure_num=figure_num,
        figure_scope=figure_scope,
        vision_available=vision_ready,
    )
    if not resolved.get("matched"):
        raise ValueError("matching figure asset not found")
    if not vision_ready:
        raise RuntimeError("vision model API key is not configured")

    img_path = Path(str(resolved["_resolved_img_path"]))
    try:
        mtime = float(img_path.stat().st_mtime)
    except Exception:
        mtime = 0.0
    loc = "zh" if str(locale or "zh").lower().startswith("zh") else "en"
    q_clean = re.sub(r"\s+", " ", str(question or "").strip())[:320]
    has_vision_model = bool(
        (settings.auto_route or settings.vision_api_key)
        and str(settings.vision_model or "").strip()
    )
    model_used = str(settings.vision_model if has_vision_model else settings.text_model).strip()
    labels = vector_label_payload(settings, resolved, img_path)
    binding = hashlib.sha256(str((resolved.get("caption"), resolved.get("page"), labels)).encode()).hexdigest()
    cache_key = f"{img_path}|{mtime}|{loc}|{model_used}|{q_clean.lower()}|{binding}"
    with _VISION_CACHE_LOCK:
        cached = _VISION_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)

    caption = str(resolved.get("caption") or "").strip()
    figure_label = str(resolved.get("figure_label") or "Figure").strip()
    source_name = str(resolved.get("source_name") or "").strip()
    data_url = _encode_image_data_url(img_path)

    if loc == "zh":
        sys_prompt = (
            "你是严谨的学术论文图表核验助手。你将同时看到论文提取的原图 PNG 与论文中的逐字图注原文。\n"
            "请严格区分【原图视觉观察】与【图注原文记载】，不得将视觉推断伪装成正文引文，也不要编造看不清的数值。\n"
            "请按以下紧凑结构输出（不超过 220 字）：\n"
            "1. **原图视觉结构**：说明子图 (a)/(b)/(c)、光路器件/箭头流向、坐标轴与曲线趋势等肉眼可见信息；\n"
            "2. **图注原文核对**：对照图注确认各子图/符号对应的物理或实验含义。"
        )
        user_text = (
            f"文献：{source_name}\n插图：{figure_label}\n"
            f"图注原文：{caption or '（未提取到独立图注）'}\n"
            + (f"关注问题：{q_clean}\n" if q_clean else "")
        )
    else:
        sys_prompt = (
            "You are a rigorous academic figure verification assistant. You receive the extracted figure image and its verbatim caption.\n"
            "Strictly separate [Visual Observation] from [Caption Text], and never invent illegible numbers.\n"
            "Respond concisely (under 180 words):\n"
            "1. **Visual Structure**: visible subpanels (a)/(b)/(c), schematic components/arrows, axes, and curve trends.\n"
            "2. **Caption Alignment**: how visible elements map to the verbatim caption."
        )
        user_text = (
            f"Paper: {source_name}\nFigure: {figure_label}\n"
            f"Verbatim caption: {caption or '(no standalone caption extracted)'}\n"
            + (f"Focus question: {q_clean}\n" if q_clean else "")
        )

    sys_prompt, user_text = with_label_context(sys_prompt, user_text, labels, loc)
    ds = DeepSeekChat(settings)
    analysis = str(
        ds.chat(
            messages=[
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": user_text},
                    ],
                },
            ],
            temperature=0.1,
            max_tokens=720,
            timeout_s=min(45.0, float(settings.timeout_s)),
            max_retries=1,
        )
        or ""
    ).strip()

    public_meta = {k: v for k, v in resolved.items() if not k.startswith("_")}
    tag_entry = record_visual_figure_tags(
        getattr(settings, "db_dir", None),
        source_path=str(public_meta.get("source_path") or source_path),
        figure_num=int(public_meta.get("figure_num") or figure_num or 0),
        figure_label=figure_label,
        page=int(public_meta.get("page") or 0),
        caption=caption,
        analysis=analysis,
    )
    result = {
        **public_meta,
        "analysis": analysis,
        "model": model_used,
        "visual_keywords": list(tag_entry.get("keywords") or extract_visual_keywords(caption, analysis)),
        "subpanels": tag_entry.get("subpanels") or parse_caption_subpanels(f"{caption}\n{analysis}"),
    }
    with _VISION_CACHE_LOCK:
        _VISION_CACHE[cache_key] = dict(result)
        if len(_VISION_CACHE) > 128:
            for k in list(_VISION_CACHE.keys())[:32]:
                _VISION_CACHE.pop(k, None)
    return result


def maybe_build_visual_figure_prompt_supplement(
    *,
    prompt: str,
    settings: Settings | None,
    bound_source_path: str,
    answer_hits: list[dict[str, Any]],
    asset_roots: list[Path],
) -> str:
    """Attach a clearly labeled qwen4-max visual figure reading when user asks about visual details of Fig. N."""
    if settings is None or not (settings.vision_api_key or settings.text_api_key):
        return ""
    q = str(prompt or "").strip()
    fig_num = extract_explicit_figure_number(q)
    if fig_num <= 0 and _VISUAL_QUERY_RE.search(q):
        cached_visual_hits = lookup_visual_figure_hits_for_query(
            getattr(settings, "db_dir", None),
            prompt=q,
            scoped_source_path=bound_source_path,
        )
        if cached_visual_hits:
            top_v = cached_visual_hits[0]
            fig_num = int(top_v.get("figure_num") or 0)
            if not bound_source_path and top_v.get("source_path"):
                bound_source_path = str(top_v["source_path"])
    if fig_num <= 0 or not _VISUAL_QUERY_RE.search(q):
        return ""
    fig_scope = extract_figure_scope_from_text(q, default_main=True)
    candidates: list[str] = []
    if str(bound_source_path or "").strip():
        candidates.append(str(bound_source_path).strip())
    for hit in list(answer_hits or [])[:3]:
        if isinstance(hit, dict):
            sp = str((hit.get("meta") or {}).get("source_path") or "").strip()
            if sp and sp not in candidates:
                candidates.append(sp)
    if not candidates:
        return ""

    locale = "zh" if re.search(r"[\u4e00-\u9fff]", q) else "en"
    for src in candidates[:1]:
        try:
            inspected = inspect_figure_with_vision(
                settings=settings,
                source_path=src,
                asset_roots=asset_roots,
                figure_num=fig_num,
                figure_scope=fig_scope,
                question=q,
                locale=locale,
            )
        except Exception:
            continue
        analysis = str(inspected.get("analysis") or "").strip()
        if not analysis:
            continue
        label = str(inspected.get("figure_label") or f"Fig. {fig_num}")
        model_name = str(inspected.get("model") or "vision_model")
        return (
            f"EXTRACTED PAPER FIGURE VISUAL INSPECTION ({label}, inspected via {model_name}):\n"
            "Rule: Keep citations [n] anchored strictly to verbatim DOC text/captions; "
            "explicitly note when a detail comes from visual inspection of the figure panels/curves.\n"
            f"{analysis}"
        )
    return ""


def _resolve_source_pdf_for_source_path(
    *,
    source_path: str,
    asset_roots: list[Path],
    pdf_root: Path | None = None,
) -> tuple[Path | None, Path | None]:
    from kb.converter.quality_center import source_pdf_for_markdown

    md_path = _resolve_markdown_under_roots(source_path, asset_roots)
    if md_path is None:
        return None, None
    pdf_path = source_pdf_for_markdown(md_path, pdf_root=pdf_root)
    if pdf_path is None or not pdf_path.is_file():
        return md_path, None
    return md_path, pdf_path


_MD_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.S)
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$", flags=re.M)
_LATEX_TEXT_WRAP_RE = re.compile(r"\\(?:text|mathrm|mathbf|mathit|mathsf)\{([^{}]+)\}")
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_STRUCT_LABEL_RE = re.compile(
    r"(?i)\b(?:fig(?:ure)?\.?\s*s?\d+[a-z]?|table\s*s?\d+|algorithm\s*\d+|eq(?:uation)?\.?\s*\(?\d+\)?)"
)


def _normalize_pdf_match_text(raw: str) -> str:
    txt = unicodedata.normalize("NFKC", str(raw or ""))
    txt = re.sub(r"[\u2010-\u2015\u2212]", "-", txt)
    txt = _MD_COMMENT_RE.sub(" ", txt)
    txt = _MD_IMAGE_RE.sub(r" \1 ", txt)
    txt = _MD_LINK_RE.sub(r" \1 ", txt)
    txt = _MD_TABLE_SEP_RE.sub(" ", txt)
    for _ in range(2):
        txt = _LATEX_TEXT_WRAP_RE.sub(r" \1 ", txt)
    txt = txt.replace("$$", " ").replace("$", " ")
    txt = _LATEX_CMD_RE.sub(" ", txt)
    txt = re.sub(r"[*_`#|{}~^]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _build_pdf_highlight_queries(raw_text: str) -> tuple[list[str], list[str], str]:
    raw_norm = unicodedata.normalize("NFKC", str(raw_text or ""))
    struct_labels: list[str] = []
    for m in _STRUCT_LABEL_RE.finditer(raw_norm):
        lbl = re.sub(r"\s+", " ", m.group(0)).strip()
        if lbl and lbl.lower() not in {x.lower() for x in struct_labels}:
            struct_labels.append(lbl)
            if lbl.lower().startswith("fig."):
                alt = re.sub(r"(?i)^fig\.\s*", "Figure ", lbl)
                struct_labels.append(alt)
            elif lbl.lower().startswith("figure "):
                alt = re.sub(r"(?i)^figure\s+", "Fig. ", lbl)
                struct_labels.append(alt)

    cleaned = _normalize_pdf_match_text(raw_text)
    if not cleaned:
        return [], struct_labels, ""

    phrases: list[str] = []
    seen_lower: set[str] = set()

    def _add_phrase(cand: str) -> None:
        c = re.sub(r"\s+", " ", cand).strip(" ,;:.-")
        if len(c) < 6:
            return
        low = c.lower()
        if low in seen_lower:
            return
        seen_lower.add(low)
        phrases.append(c)

    if len(cleaned) <= 130:
        _add_phrase(cleaned)

    clauses = re.split(r"(?<=[.;:!?])\s+|\s+[—–]\s+", cleaned)
    for clause in clauses:
        words = clause.split()
        if 3 <= len(words) <= 14:
            _add_phrase(" ".join(words))
        elif len(words) > 14:
            for start in range(0, min(len(words) - 5, 28), 7):
                _add_phrase(" ".join(words[start : start + 8]))
        if len(phrases) >= 8:
            break

    if not phrases:
        words = cleaned.split()
        if len(words) >= 2:
            _add_phrase(" ".join(words[: min(10, len(words))]))

    return phrases[:8], struct_labels[:4], cleaned


def _merge_and_normalize_pdf_rects(
    rects: list[tuple[float, float, float, float]],
    *,
    page_width: float,
    page_height: float,
    max_boxes: int = 16,
) -> list[dict[str, float]]:
    if not rects or page_width <= 1.0 or page_height <= 1.0:
        return []
    valid: list[list[float]] = []
    for x0, y0, x1, y1 in rects:
        if x1 <= x0 or y1 <= y0:
            continue
        # Reject full-page background/artifact rects
        if (x1 - x0) > page_width * 0.96 and (y1 - y0) > page_height * 0.88:
            continue
        valid.append([float(x0), float(y0), float(x1), float(y1)])
    if not valid:
        return []

    valid.sort(key=lambda r: (round(r[1], 1), r[0]))
    merged: list[list[float]] = []
    for r in valid:
        if not merged:
            merged.append(r)
            continue
        prev = merged[-1]
        prev_h = max(1.0, prev[3] - prev[1])
        cur_h = max(1.0, r[3] - r[1])
        prev_cy = 0.5 * (prev[1] + prev[3])
        cur_cy = 0.5 * (r[1] + r[3])
        same_line = abs(prev_cy - cur_cy) <= max(prev_h, cur_h) * 0.58
        horiz_close = r[0] <= prev[2] + 26.0 and r[2] >= prev[0] - 8.0
        if same_line and horiz_close:
            prev[0] = min(prev[0], r[0])
            prev[1] = min(prev[1], r[1])
            prev[2] = max(prev[2], r[2])
            prev[3] = max(prev[3], r[3])
        else:
            merged.append(r)

    pad = 1.6
    out: list[dict[str, float]] = []
    for x0, y0, x1, y1 in merged[:max_boxes]:
        bx0 = max(0.0, x0 - pad)
        by0 = max(0.0, y0 - pad)
        bx1 = min(page_width, x1 + pad)
        by1 = min(page_height, y1 + pad)
        out.append(
            {
                "x": round(bx0 / page_width, 4),
                "y": round(by0 / page_height, 4),
                "w": round(max(0.004, (bx1 - bx0) / page_width), 4),
                "h": round(max(0.004, (by1 - by0) / page_height), 4),
            }
        )
    return out


def _partial_highlight_boxes(pdf_page: Any, highlight_text: str) -> list[dict[str, float]]:
    raw = str(highlight_text or "").strip()
    if not raw:
        return []
    rect = getattr(pdf_page, "rect", None)
    if rect is None:
        return []
    pw = float(getattr(rect, "width", 0.0) or 0.0)
    ph = float(getattr(rect, "height", 0.0) or 0.0)
    if pw <= 1.0 or ph <= 1.0:
        return []

    phrases, struct_labels, cleaned = _build_pdf_highlight_queries(raw)
    raw_rects: list[tuple[float, float, float, float]] = []

    for phrase in phrases:
        try:
            hits = search_pdf_text(pdf_page, phrase)
        except Exception:
            hits = []
        for h in hits[:6]:
            raw_rects.append((float(h.x0), float(h.y0), float(h.x1), float(h.y1)))

    if not raw_rects and cleaned:
        # Word-sequence fallback for wrapped columns, tables, and equations
        q_tokens = [
            tok
            for tok in re.findall(r"[a-z0-9]{2,}", cleaned.lower())
            if tok not in {"the", "and", "for", "with", "from", "that", "this", "are", "was", "were"}
        ]
        if q_tokens:
            q_set = set(q_tokens[:24])
            try:
                words = list(get_pdf_text(pdf_page, "words") or [])
            except Exception:
                words = []
            by_block: dict[int, list[tuple[float, float, float, float, str]]] = {}
            for item in words:
                if len(item) < 6:
                    continue
                x0, y0, x1, y1, w_txt, blk_no = item[:6]
                norm_w = unicodedata.normalize("NFKC", str(w_txt or "")).lower()
                by_block.setdefault(int(blk_no), []).append((float(x0), float(y0), float(x1), float(y1), norm_w))

            best_blk_rects: list[tuple[float, float, float, float]] = []
            best_overlap = 0
            min_needed = 1 if len(q_set) == 1 else (2 if len(q_set) <= 3 else 3)
            for blk_words in by_block.values():
                matched_tokens: set[str] = set()
                cand_rects: list[tuple[float, float, float, float]] = []
                for x0, y0, x1, y1, norm_w in blk_words:
                    sub_toks = re.findall(r"[a-z0-9]{2,}", norm_w)
                    hit_sub = [t for t in sub_toks if t in q_set]
                    if hit_sub:
                        matched_tokens.update(hit_sub)
                        cand_rects.append((x0, y0, x1, y1))
                if len(matched_tokens) >= min_needed and len(matched_tokens) > best_overlap:
                    best_overlap = len(matched_tokens)
                    best_blk_rects = cand_rects
            if best_blk_rects:
                raw_rects.extend(best_blk_rects[:24])

    if not raw_rects and struct_labels:
        for lbl in struct_labels:
            try:
                hits = search_pdf_text(pdf_page, lbl)
            except Exception:
                hits = []
            for h in hits[:4]:
                raw_rects.append((float(h.x0), float(h.y0), float(h.x1), float(h.y1)))
            if raw_rects:
                break

    if raw_rects and getattr(pdf_page, "rotation", 0):
        import fitz

        rotation = pdf_page.rotation_matrix
        raw_rects = [tuple(fitz.Rect(r) * rotation) for r in raw_rects]
    return _merge_and_normalize_pdf_rects(raw_rects, page_width=pw, page_height=ph)


def _page_highlight(pdf_page: Any, highlight_text: str) -> tuple[str, list[dict[str, float]]]:
    raw = str(highlight_text or "").strip()
    if not raw:
        return "none", []
    try:
        kind, boxes = passage_geometry(pdf_page, raw)
        if kind != "none":
            return kind, boxes
    except (AttributeError, ImportError, KeyError, RuntimeError, TypeError, ValueError):
        # Some pages do not expose individual glyphs. Keep the older locator
        # available for structured labels and converted Markdown.
        pass
    if is_table_row(raw):
        # A shared label or neighboring number is not evidence for a missing row.
        return "none", []
    boxes = _partial_highlight_boxes(pdf_page, raw)
    return ("partial" if boxes else "none"), boxes


def locate_pdf_page_highlight_boxes(pdf_page: Any, highlight_text: str) -> list[dict[str, float]]:
    return _page_highlight(pdf_page, highlight_text)[1]


_KB_PAGE_MARKER_SPLIT_RE = re.compile(r"<!--\s*kb_page:\s*(\d+)\s*-->", flags=re.I)


def extract_markdown_page_slice(md_path: Path, page: int) -> str:
    try:
        raw = md_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""
    target_page = max(1, int(page or 1))
    matches = list(_KB_PAGE_MARKER_SPLIT_RE.finditer(raw))
    if not matches:
        return raw.strip()[:6000] if target_page == 1 else ""
    chunks: list[str] = []
    for idx, m in enumerate(matches):
        try:
            marker_page = int(m.group(1))
        except Exception:
            continue
        if marker_page != target_page:
            continue
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
        seg = raw[start:end].strip()
        if seg:
            chunks.append(seg)
    return "\n\n".join(chunks)[:8000]


def resolve_source_pdf_page_info(
    *,
    source_path: str,
    asset_roots: list[Path],
    pdf_root: Path | None = None,
    page: int = 1,
    highlight_text: str = "",
    include_markdown: bool = False,
) -> dict[str, Any]:
    md_path, pdf_path = _resolve_source_pdf_for_source_path(
        source_path=source_path,
        asset_roots=asset_roots,
        pdf_root=pdf_root,
    )
    req_page = max(1, int(page or 1))
    md_slice = extract_markdown_page_slice(md_path, req_page) if (include_markdown and md_path is not None) else ""
    if md_path is None or pdf_path is None:
        res_unavail: dict[str, Any] = {
            "available": False,
            "page": req_page,
            "page_count": 0,
            "pdf_name": "",
            "image_url": "",
            "highlight_matched": False,
            "highlight_boxes": [],
        }
        if include_markdown:
            res_unavail["markdown_page_text"] = md_slice
        return res_unavail
    try:
        import fitz
    except Exception:
        res_nofitz: dict[str, Any] = {
            "available": False,
            "page": req_page,
            "page_count": 0,
            "pdf_name": pdf_path.name,
            "image_url": "",
            "highlight_matched": False,
            "highlight_boxes": [],
        }
        if include_markdown:
            res_nofitz["markdown_page_text"] = md_slice
        return res_nofitz
    highlight_kind = "none"
    highlight_boxes: list[dict[str, float]] = []
    subpanels: list[dict[str, Any]] = []
    clamped_page = 1
    try:
        with fitz.open(pdf_path) as doc:
            page_count = int(doc.page_count or 0)
            if page_count > 0:
                clamped_page = max(1, min(page_count, req_page))
                pdf_page_obj = doc[clamped_page - 1]
                page_md_for_panels = md_slice or extract_markdown_page_slice(md_path, clamped_page)
                subpanels = extract_pdf_page_subpanels(
                    pdf_page_obj,
                    f"{highlight_text}\n{page_md_for_panels}",
                )
                if str(highlight_text or "").strip():
                    highlight_kind, highlight_boxes = _page_highlight(
                        pdf_page_obj,
                        highlight_text,
                    )
    except Exception:
        page_count = 0
    if page_count <= 0:
        res_empty: dict[str, Any] = {
            "available": False,
            "page": 1,
            "page_count": 0,
            "pdf_name": pdf_path.name,
            "image_url": "",
            "highlight_matched": False,
            "highlight_boxes": [],
        }
        if include_markdown:
            res_empty["markdown_page_text"] = md_slice
        return res_empty
    if include_markdown and clamped_page != req_page:
        md_slice = extract_markdown_page_slice(md_path, clamped_page)
    roots = unique_resolved_roots(asset_roots)
    safe_source_id = root_relative_file_id(md_path, roots) or str(source_path or "").strip()
    image_url = f"/api/figures/page-render?source_path={quote(safe_source_id, safe='')}&page={clamped_page}&dpi=160"
    out_info: dict[str, Any] = {
        "available": True,
        "page": clamped_page,
        "page_count": page_count,
        "pdf_name": pdf_path.name,
        "source_id": safe_source_id,
        "image_url": image_url,
        "highlight_matched": bool(highlight_boxes),
        "highlight_match_kind": highlight_kind,
        "highlight_boxes": highlight_boxes,
        "subpanels": subpanels,
    }
    if include_markdown:
        out_info["markdown_page_text"] = md_slice
    return out_info


def render_source_pdf_page_png(
    *,
    source_path: str,
    asset_roots: list[Path],
    pdf_root: Path | None = None,
    page: int = 1,
    dpi: int = 160,
) -> bytes:
    _md_path, pdf_path = _resolve_source_pdf_for_source_path(
        source_path=source_path,
        asset_roots=asset_roots,
        pdf_root=pdf_root,
    )
    if pdf_path is None:
        raise ValueError("source PDF not found for this document")
    try:
        import fitz
    except Exception as exc:
        raise RuntimeError("PyMuPDF (fitz) is unavailable") from exc

    clamped_dpi = max(96, min(280, int(dpi or 160)))
    try:
        mtime = float(pdf_path.stat().st_mtime)
    except Exception:
        mtime = 0.0
    resolved_key = str(resolved_path(pdf_path))

    with fitz.open(pdf_path) as doc:
        page_count = int(doc.page_count or 0)
        if page_count <= 0:
            raise ValueError("source PDF has no pages")
        clamped_page = max(1, min(page_count, int(page or 1)))
        cache_key = (resolved_key, mtime, clamped_page, clamped_dpi)
        with _PDF_PAGE_CACHE_LOCK:
            cached = _PDF_PAGE_CACHE.get(cache_key)
            if cached is not None:
                return cached
        scale = float(clamped_dpi) / 72.0
        pix = doc[clamped_page - 1].get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        png_bytes = bytes(pix.tobytes("png"))

    with _PDF_PAGE_CACHE_LOCK:
        if len(_PDF_PAGE_CACHE) >= _PDF_PAGE_CACHE_MAX:
            oldest = next(iter(_PDF_PAGE_CACHE), None)
            if oldest is not None:
                _PDF_PAGE_CACHE.pop(oldest, None)
        _PDF_PAGE_CACHE[cache_key] = png_bytes
    return png_bytes
