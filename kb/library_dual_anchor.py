from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from kb.converter.quality_gate import _unreliable_pages_from_report
from kb.converter.quality_repair import load_conversion_quality_result
from kb.paper_guide_answer_selection import _merge_same_source_answer_hits
from kb.source_blocks import load_source_blocks, normalize_match_text
from kb.tokenize import tokenize

_LIMITS_FACET_RE = re.compile(
    r"(?i)(?:优缺点|优势.{0,14}(?:缺点|局限|挑战|不足|瓶颈)|(?:缺点|局限性?|核心挑战|主要挑战|瓶颈|权衡)|"
    r"\bpros?\s+and\s+cons?\b|\badvantages?\s+and\s+(?:disadvantages?|limitations?|drawbacks?)\b|"
    r"\bstrengths?\s+and\s+(?:weaknesses|limitations?)\b|\blimitations?\b|\bbottlenecks?\b|\btrade[\s-]?offs?\b)"
)
_CONCEPT_FACET_RE = re.compile(
    r"(?i)(?:原理|机制|如何实现|怎么实现|核心方法|架构|\bhow\s+does\b|\bprinciple\b|\bmechanism\b|\barchitecture\b)"
)
_QUANT_OR_SETUP_FACET_RE = re.compile(
    r"(?i)(?:指标|分辨率|景深|帧率|速度|阈值|效率|多少|几倍|提升|型号|探测器|调制器|"
    r"\bresolution\b|\bdepth\s+of\s+field\b|\bframe\s+rate\b|\bfps\b|\bpsnr\b|\bssim\b|\bthreshold\b|\bsetup\b)"
)
_EXPERIMENT_CONCLUSION_FACET_RE = re.compile(
    r"(?i)(?:实验结论|实验结果|什么条件下.{0,16}(?:更推荐|更适合|更优|更好)|何时(?:推荐|选择|更优)|"
    r"定量对比|实验对比|对比结果|"
    r"\bexperimental\s+(?:results?|conclusions?|comparison)\b|\bwhen\s+to\s+(?:use|choose|prefer)\b|"
    r"\bunder\s+what\s+conditions?\b.*\b(?:prefer|recommend|better)\b)"
)
_TABLE_QUERY_INTENT_RE = re.compile(
    r"(?i)(?:\btable\s*\d+\b|实验表|表格|表\s*\d+|\bpsnr\b|\bssim\b|定量对比|定量数值|定量结果)"
)
_BEGINNER_OVERVIEW_RE = re.compile(
    r"(?i)(?:初学者|刚接触|入门|小白|通俗解释|通俗讲|什么是[^，。？?\n]{2,26}[？?]|"
    r"\bbeginner\b|\bplain\s+language\b|\bintuitive\s+introduction\b)"
)
_REVIEW_OR_FOUNDATION_SOURCE_RE = re.compile(
    r"(?i)(?:\breview\b|\bsurvey\b|principles[-_\s]+and[-_\s]+prospects|12[-_\s]+years[-_\s]+on|"
    r"advances[-_\s]+and[-_\s]+challenges|via[-_\s]+compressive[-_\s]+sampling)"
)
_STANDALONE_TABLE_CAPTION_RE = re.compile(
    r"(?i)^\s*\*{0,2}\s*table\s*(\d+)\b"
)
_BACKMATTER_SKIP_RE = re.compile(
    r"(?i)(?:^|\s)(?:references?|bibliography|works\s+cited|acknowledg(?:e)?ments?|funding|"
    r"author\s+contributions?|competing\s+interests?|data(?:\s+and\s+code)?\s+availability|"
    r"code\s+availability|disclosures?|conflicts?\s+of\s+interest)(?:\s|$)"
)
_LIMIT_CUE_PATTERNS = (
    r"\blimitations?\b",
    r"\bchallenges?\b",
    r"\bdrawbacks?\b",
    r"\bdisadvantages?\b",
    r"\bbottlenecks?\b",
    r"\btrade[\s-]?offs?\b",
    r"\bacquisition\s+time\b",
    r"\breconstruction\s+time\b",
    r"\bcomputational\s+cost\b",
    r"\bframe\s+rate\b",
    r"\blimited\s+frame\s+rate\b",
    r"\blimited\s+their\s+use\b",
    r"\bsuffers?\s+from\b",
    r"\bat\s+the\s+cost\s+of\b",
    r"\breduce\s+both\s+the\s+data\s+acquisition\s+time\b",
    r"\bindispensable\b",
    r"\bhowever\b",
    r"\bremains?\s+(?:a|an|challenging|difficult|limited)\b",
)
_QUANT_UNIT_RE = re.compile(
    r"(?i)\b\d+(?:\.\d+)?\s*(?:nm|μm|um|mm|cm|hz|khz|mhz|fps|s|ms|μs|db|mw|μw|uw|w|%|times|fold)\b|\d+\s*[×x]\s*\d+"
)


def _excluded_pages_for_markdown(src: Path) -> set[int]:
    report = load_conversion_quality_result(src)
    pages = set(_unreliable_pages_from_report(report))
    for item in list(report.get("evidence_unreliable_pages") or []):
        if str(item or "").isdigit() and int(item) > 0:
            pages.add(int(item))
    return pages


def _block_overlaps_excluded_pages(blk: dict[str, Any], excluded_pages: set[int]) -> bool:
    if not excluded_pages:
        return False
    p0 = int(blk.get("page_start") or 0)
    p1 = int(blk.get("page_end") or p0 or 0)
    if p0 <= 0:
        return False
    return any(p in excluded_pages for p in range(p0, max(p0, p1) + 1))


def _match_primary_block(hit: dict[str, Any], blocks: list[dict[str, Any]], excluded_pages: set[int]) -> dict[str, Any] | None:
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    target_id = str(meta.get("block_id") or "").strip()
    if target_id:
        for blk in blocks:
            if str(blk.get("block_id") or "").strip() == target_id:
                if not _block_overlaps_excluded_pages(blk, excluded_pages):
                    return blk
    raw_candidates = [str(hit.get("text") or "")]
    for key in ("ref_show_snippets", "ref_snippets"):
        vals = meta.get(key)
        if isinstance(vals, list):
            raw_candidates.extend(str(v or "") for v in vals if str(v or "").strip())
    norm_targets = [normalize_match_text(c) for c in raw_candidates if len(normalize_match_text(c)) >= 32]
    if not norm_targets:
        return None

    best_blk: dict[str, Any] | None = None
    best_score = 0.0
    target_tokens = {t for t in tokenize(norm_targets[0]) if len(t) >= 3}
    for blk in blocks:
        if not isinstance(blk, dict):
            continue
        p0 = int(blk.get("page_start") or 0)
        if p0 <= 0 or _block_overlaps_excluded_pages(blk, excluded_pages):
            continue
        if str(blk.get("kind") or "").strip().lower() == "heading":
            continue
        b_raw = str(blk.get("raw_text") or blk.get("text") or "").strip()
        if len(b_raw) < 45:
            continue
        b_norm = normalize_match_text(b_raw)
        if not b_norm:
            continue
        score = 0.0
        for nt in norm_targets[:2]:
            probe = nt[:180]
            if probe and (probe in b_norm or b_norm[:180] in nt):
                score = max(score, 100.0)
                break
        if score < 100.0 and target_tokens:
            b_tokens = {t for t in tokenize(b_norm) if len(t) >= 3}
            overlap = len(target_tokens & b_tokens) / max(1, len(target_tokens))
            if overlap >= 0.55:
                score = max(score, 50.0 * overlap)
        if score > best_score:
            best_score = score
            best_blk = blk
    return best_blk if best_score >= 28.0 else None


def _block_to_hit(base_hit: dict[str, Any], block: dict[str, Any], *, score: float) -> dict[str, Any]:
    base_meta = dict(base_hit.get("meta") or {})
    body = str(block.get("raw_text") or block.get("text") or "").strip()
    p0 = int(block.get("page_start") or 0)
    p1 = int(block.get("page_end") or p0 or 0)
    meta = {
        **base_meta,
        "block_id": str(block.get("block_id") or "").strip(),
        "anchor_id": str(block.get("anchor_id") or "").strip(),
        "anchor_kind": str(block.get("kind") or "").strip(),
        "heading_path": str(block.get("heading_path") or base_meta.get("heading_path") or "").strip(),
        "page_start": p0,
        "page_end": p1 if p1 > 0 else p0,
        "ref_show_snippets": [body] if body else [],
        "ref_snippets": [body] if body else [],
    }
    return {
        **base_hit,
        "text": body,
        "score": float(score),
        "meta": meta,
    }


_PROS_AND_CONS_BOTH_RE = re.compile(
    r"(?i)(?:优缺点|优势.{0,14}(?:缺点|局限|挑战|不足|瓶颈)|"
    r"\bpros?\s+and\s+cons?\b|\badvantages?\s+and\s+(?:disadvantages?|limitations?|drawbacks?)\b|"
    r"\bstrengths?\s+and\s+(?:weaknesses|limitations?)\b)"
)
_PROS_CUE_PATTERNS = (
    r"\badvantages?\b",
    r"\btwo\s+major\s+advantages?\b",
    r"\bbenefits?\b",
    r"\bstrengths?\b",
    r"\bmerits?\b",
    r"\bsuperior\b",
    r"\blow[- ]cost\b",
)
_OPEN_MULTI_PAPER_INTENT_RE = re.compile(
    r"(?i)(?:综述|哪些(?:论文|文献|工作|方法|研究)|其他(?:论文|文献|工作)|对比|比较|相比|区别|异同|关系|主线|搭配|"
    r"\b(?:versus|vs\.?|compare|compared\s+with|other\s+papers|which\s+papers|reviews?|surveys?|relationship)\b)"
)
_ADDITIONAL_UNNAMED_PAPERS_RE = re.compile(
    r"(?i)(?:还有哪些|其他(?:论文|文献|综述)|other\s+papers|what\s+other)"
)


def _focus_explicitly_named_library_hits(hits: list[dict[str, Any]], prompt: str) -> list[dict[str, Any]]:
    if len(hits) <= 1:
        return hits
    explicit_hits = [
        h
        for h in hits
        if float(((h.get("meta") or {}) if isinstance(h.get("meta"), dict) else {}).get("explicit_doc_match_score") or 0.0) >= 7.5
    ]
    if len(explicit_hits) >= 2 and not _ADDITIONAL_UNNAMED_PAPERS_RE.search(prompt):
        return explicit_hits
    if len(explicit_hits) == 1 and not _OPEN_MULTI_PAPER_INTENT_RE.search(prompt):
        return explicit_hits
    return hits


_ANAPHORIC_CHILD_START_RE = re.compile(
    r"(?i)^\s*(?:where\b|here\b|in\s+this\s+(?:setup|experiment|configuration|regime|case|section)\b|"
    r"under\s+(?:this|these)\b|with\s+(?:this|these)\b|as\s+shown\s+in\b|therefore\b|thus\b|consequently\b)"
)


def _find_full_table_markdown(
    *,
    blocks: list[dict[str, Any]],
    excluded_pages: set[int],
    table_blk_id: str = "",
    table_num: int = 0,
    q_tokens: set[str] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    q_toks = q_tokens or set()
    chosen_idx = -1

    if table_blk_id:
        for i, b in enumerate(blocks):
            if str(b.get("block_id") or "").strip() == table_blk_id and not _block_overlaps_excluded_pages(b, excluded_pages):
                if str(b.get("kind") or "").strip().lower() == "table" or str(b.get("raw_text") or "").count("|") >= 6:
                    chosen_idx = i
                    break

    if chosen_idx < 0 and table_num > 0:
        cap_re = re.compile(rf"(?i)^\s*\**table\s*{table_num}\b")
        for i, b in enumerate(blocks):
            if _block_overlaps_excluded_pages(b, excluded_pages):
                continue
            raw = str(b.get("raw_text") or b.get("text") or "").strip()
            kind = str(b.get("kind") or "").strip().lower()
            if (kind == "table" or raw.count("|") >= 6) and re.search(rf"(?i)\btable\s*{table_num}\b", raw):
                chosen_idx = i
                break
            if cap_re.search(raw):
                for nb_off in (1, -1, 2):
                    j = i + nb_off
                    if 0 <= j < len(blocks) and not _block_overlaps_excluded_pages(blocks[j], excluded_pages):
                        nb_raw = str(blocks[j].get("raw_text") or blocks[j].get("text") or "").strip()
                        if str(blocks[j].get("kind") or "").strip().lower() == "table" or nb_raw.count("|") >= 6:
                            chosen_idx = j
                            break
                if chosen_idx >= 0:
                    break

    if chosen_idx < 0 and q_toks:
        best_sc = 0.0
        for i, b in enumerate(blocks):
            if _block_overlaps_excluded_pages(b, excluded_pages):
                continue
            raw = str(b.get("raw_text") or b.get("text") or "").strip()
            if (str(b.get("kind") or "").strip().lower() != "table" and raw.count("|") < 6) or len(raw) > 3600:
                continue
            neighbor_cap = ""
            if i > 0:
                prev_raw = str(blocks[i - 1].get("raw_text") or "").strip()
                if _STANDALONE_TABLE_CAPTION_RE.match(prev_raw):
                    neighbor_cap = prev_raw
            surface = f"{neighbor_cap} {b.get('heading_path') or ''} {raw[:1200]}"
            toks = {t.lower() for t in tokenize(surface) if len(t) >= 2}
            sc = 2.0 * len(q_toks & toks)
            if any(m in surface.lower() for m in ("psnr", "ssim", "average", "mean")):
                sc += 3.5
            if sc > best_sc:
                best_sc = sc
                chosen_idx = i

    if chosen_idx < 0:
        return None, ""
    tbl_blk = blocks[chosen_idx]
    tbl_raw = str(tbl_blk.get("raw_text") or tbl_blk.get("text") or "").strip()
    if not tbl_raw or len(tbl_raw) > 3600:
        return None, ""
    caption_prefix = ""
    for off in (-1, 1):
        j = chosen_idx + off
        if 0 <= j < len(blocks) and not _block_overlaps_excluded_pages(blocks[j], excluded_pages):
            c_raw = str(blocks[j].get("raw_text") or blocks[j].get("text") or "").strip()
            if _STANDALONE_TABLE_CAPTION_RE.match(c_raw) and len(c_raw) <= 360 and c_raw not in tbl_raw:
                caption_prefix = c_raw
                break
    combined = f"{caption_prefix}\n{tbl_raw}".strip() if caption_prefix else tbl_raw
    return tbl_blk, combined


def _enrich_table_hit_with_section_context(
    hit: dict[str, Any],
    *,
    blocks: list[dict[str, Any]],
    excluded_pages: set[int],
    q_tokens: set[str],
    requested_table_nums: list[int] | None = None,
) -> dict[str, Any]:
    meta = dict(hit.get("meta") or {})
    table_num = int(meta.get("table_number") or 0)
    if table_num <= 0:
        m_num = re.search(r"(?i)\btable\s*(\d+)\b", str(hit.get("text") or ""))
        if m_num:
            table_num = int(m_num.group(1))
    table_blk_id = str(meta.get("table_block_id") or meta.get("block_id") or "").strip()
    target_h_norm = normalize_match_text(str(meta.get("heading_path") or ""))
    table_pos = next(
        (i for i, b in enumerate(blocks) if str(b.get("block_id") or "").strip() == table_blk_id),
        -1,
    )
    table_ref_re = re.compile(rf"(?i)\btable\s*{table_num}\b") if table_num > 0 else None

    _tbl_blk, full_tbl_md = _find_full_table_markdown(
        blocks=blocks,
        excluded_pages=excluded_pages,
        table_blk_id=table_blk_id,
        table_num=table_num,
        q_tokens=q_tokens,
    )
    extra_tbl_mds: list[str] = []
    for req_num in list(requested_table_nums or []):
        if req_num <= 0 or req_num == table_num:
            continue
        _extra_blk, extra_md = _find_full_table_markdown(
            blocks=blocks,
            excluded_pages=excluded_pages,
            table_num=req_num,
            q_tokens=q_tokens,
        )
        if extra_md and extra_md != full_tbl_md and extra_md not in extra_tbl_mds:
            extra_tbl_mds.append(extra_md)

    best_txt = ""
    best_sc = 0.0
    for idx, blk in enumerate(blocks):
        if not isinstance(blk, dict):
            continue
        if _block_overlaps_excluded_pages(blk, excluded_pages):
            continue
        if str(blk.get("kind") or "").strip().lower() not in {"paragraph", "list_item"}:
            continue
        raw_txt = str(blk.get("raw_text") or blk.get("text") or "").strip()
        if len(raw_txt) < 65 or len(raw_txt) > 1250:
            continue
        if re.match(r"^\s*\*{0,2}\s*(?:fig(?:ure)?\.?|table)\s*\d+\b[:.]", raw_txt, flags=re.I):
            continue
        h_norm = normalize_match_text(str(blk.get("heading_path") or ""))
        if _BACKMATTER_SKIP_RE.search(h_norm):
            continue
        sc = 0.0
        if table_ref_re is not None and table_ref_re.search(raw_txt):
            sc += 14.0
        if table_pos >= 0 and abs(idx - table_pos) <= 2 and (not target_h_norm or h_norm == target_h_norm):
            sc += 9.5 - abs(idx - table_pos)
        if sc <= 0.0:
            continue
        blk_toks = {t.lower() for t in tokenize(raw_txt[:500]) if len(t) >= 3}
        sc += min(6.0, 1.2 * len(q_tokens & blk_toks))
        if sc > best_sc:
            best_sc = sc
            best_txt = raw_txt

    cur_txt = str(hit.get("text") or "").strip()
    has_section_ctx = bool(best_txt and best_sc >= 7.5)
    packed_tables = [md for md in [full_tbl_md, *extra_tbl_mds] if md and md not in cur_txt]
    has_full_tbl = bool(packed_tables)
    if not has_section_ctx and not has_full_tbl:
        return hit

    enriched_text = cur_txt
    if has_full_tbl:
        joined_tables = "\n\n".join(packed_tables)
        enriched_text = f"{cur_txt}\n\n{joined_tables}".strip() if cur_txt else joined_tables
        meta["full_table_markdown"] = joined_tables
        meta["whole_table_packed"] = True
    snippets = [s for s in [cur_txt, *packed_tables, best_txt if has_section_ctx else ""] if s]
    if has_section_ctx:
        meta["parent_context_passage"] = best_txt
    meta["ref_show_snippets"] = snippets
    meta["ref_snippets"] = snippets
    return {**hit, "text": enriched_text, "meta": meta}


def _find_parent_or_definition_neighbor(
    *,
    primary_blk: dict[str, Any],
    blocks: list[dict[str, Any]],
    excluded_pages: set[int],
) -> dict[str, Any] | None:
    primary_id = str(primary_blk.get("block_id") or "").strip()
    primary_idx = next(
        (i for i, b in enumerate(blocks) if str(b.get("block_id") or "").strip() == primary_id),
        -1,
    )
    if primary_idx < 0:
        return None
    primary_kind = str(primary_blk.get("kind") or "").strip().lower()
    primary_raw = str(primary_blk.get("raw_text") or primary_blk.get("text") or "").strip()
    is_math_child = primary_kind == "equation" or "$$" in primary_raw
    needs_parent = (
        is_math_child
        or primary_kind in {"figure", "table"}
        or len(primary_raw) < 360
        or bool(_ANAPHORIC_CHILD_START_RE.search(primary_raw))
    )
    if not needs_parent:
        return None

    primary_h_norm = normalize_match_text(str(primary_blk.get("heading_path") or ""))
    candidate_offsets = (1, -1, -2) if is_math_child else (-1, 1, -2)
    best_nb: dict[str, Any] | None = None
    best_sc = 0.0
    for offset in candidate_offsets:
        nb_idx = primary_idx + offset
        if nb_idx < 0 or nb_idx >= len(blocks):
            continue
        nb = blocks[nb_idx]
        if not isinstance(nb, dict) or not nb.get("block_id") or not nb.get("anchor_id"):
            continue
        if int(nb.get("page_start") or 0) <= 0 or _block_overlaps_excluded_pages(nb, excluded_pages):
            continue
        if str(nb.get("kind") or "").strip().lower() not in {"paragraph", "list_item"}:
            continue
        nb_h_norm = normalize_match_text(str(nb.get("heading_path") or ""))
        if _BACKMATTER_SKIP_RE.search(nb_h_norm):
            continue
        if primary_h_norm and nb_h_norm and nb_h_norm != primary_h_norm:
            continue
        nb_raw = str(nb.get("raw_text") or nb.get("text") or "").strip()
        if len(nb_raw) < 55 or len(nb_raw) > 1350:
            continue
        sc = 10.0 - abs(offset) * 1.5
        if is_math_child and offset == 1 and re.match(r"(?i)^\s*(?:where|here|with|denotes?)\b", nb_raw):
            sc += 6.0
        elif not is_math_child and offset == -1:
            sc += 3.0
        if sc > best_sc:
            best_sc = sc
            best_nb = nb
    return best_nb


def _promote_beginner_overview_hits(hits: list[dict[str, Any]], prompt: str) -> list[dict[str, Any]]:
    if len(hits) <= 1 or not _BEGINNER_OVERVIEW_RE.search(prompt):
        return hits
    if any(
        float(((h.get("meta") or {}) if isinstance(h.get("meta"), dict) else {}).get("explicit_doc_match_score") or 0.0) >= 7.5
        for h in hits
    ):
        return hits

    def _overview_rank(idx_and_hit: tuple[int, dict[str, Any]]) -> tuple[int, int]:
        idx, h = idx_and_hit
        meta = h.get("meta") if isinstance(h.get("meta"), dict) else {}
        src = str(meta.get("source_path") or meta.get("source_name") or "")
        hd = str(meta.get("heading_path") or "").lower()
        is_review = bool(_REVIEW_OR_FOUNDATION_SOURCE_RE.search(src))
        is_ablation_or_exp = any(k in hd for k in ("ablation", "experiment", "dataset", "4.3", "4.4"))
        if is_review and not is_ablation_or_exp:
            bucket = 0
        elif is_review:
            bucket = 1
        elif not is_ablation_or_exp:
            bucket = 2
        else:
            bucket = 3
        return (bucket, idx)

    return [h for _, h in sorted(enumerate(hits), key=_overview_rank)]


def _inject_cached_visual_figure_anchors(hits: list[dict[str, Any]], prompt: str) -> list[dict[str, Any]]:
    if not hits or not re.search(
        r"(?i)(?:图\s*\d+|子图|面板|光路|横轴|纵轴|\bfig(?:ure)?\.?\s*\d+|\bpanel\s+[a-f]\b|\bsubpanel\b|\baxes\b|\baxis\b)",
        prompt,
    ):
        return hits
    first_src = str(((hits[0].get("meta") or {}) if isinstance(hits[0].get("meta"), dict) else {}).get("source_path") or "").strip()
    if not first_src:
        return hits
    p_obj = Path(first_src)
    db_cand = p_obj.parent.parent if p_obj.parent.is_dir() else None
    if db_cand is None or not (db_cand / "visual_figure_tags.json").is_file():
        return hits
    from kb.figure_subpanels_and_visual_tags import lookup_visual_figure_hits_for_query

    # Complement only sources retained after scope and explicit-title filtering.
    sources = {str((h.get("meta") or {}).get("source_path") or "") for h in hits}
    visual_matches = lookup_visual_figure_hits_for_query(db_cand, prompt=prompt, allowed_source_paths=sources)
    if not visual_matches:
        return hits
    top_fig = visual_matches[0]
    fig_caption = str(top_fig.get("caption") or "").strip()
    fig_src = str(top_fig.get("source_path") or "").strip()
    if not fig_caption or not fig_src:
        return hits
    already_present = any(
        fig_caption[:60].lower() in str(h.get("text") or "").lower()
        for h in hits[:3]
    )
    if already_present:
        return hits
    top_score = float(hits[0].get("score") or 5.0)
    synthetic = {
        "text": fig_caption,
        "score": top_score + 0.25,
        "meta": {
            "source_path": fig_src,
            "page_start": int(top_fig.get("page") or 1),
            "heading_path": str(top_fig.get("figure_label") or f"Figure {top_fig.get('figure_num')}"),
            "visual_tag_matched": True,
            "visual_keywords": list(top_fig.get("keywords") or []),
        },
    }
    return [synthetic, *hits]


def enrich_library_hits_with_complementary_passages(
    answer_hits: list[dict[str, Any]],
    *,
    prompt: str,
    query_variants: list[str] | None = None,
    max_docs: int = 3,
) -> list[dict[str, Any]]:
    """Bundle verified complementary or parent-child context blocks for open-library hits."""
    hits = [dict(h) for h in list(answer_hits or []) if isinstance(h, dict)]
    if not hits:
        return hits
    q = str(prompt or "").strip()
    hits = _focus_explicitly_named_library_hits(hits, q)
    hits = _promote_beginner_overview_hits(hits, q)
    hits = _inject_cached_visual_figure_anchors(hits, q)
    wants_limits = bool(_LIMITS_FACET_RE.search(q))
    wants_both_pros_and_cons = bool(_PROS_AND_CONS_BOTH_RE.search(q))
    wants_exp_conclusion = bool(_EXPERIMENT_CONCLUSION_FACET_RE.search(q))
    wants_table_query = bool(_TABLE_QUERY_INTENT_RE.search(q))
    wants_quant_or_setup = bool(_CONCEPT_FACET_RE.search(q) and _QUANT_OR_SETUP_FACET_RE.search(q))
    explicit_tbl_nums = list(
        dict.fromkeys(int(m) for m in re.findall(r"(?i)(?:\btable\s*|表\s*)(\d+)\b", q) if int(m) > 0)
    )[:3]
    explicit_tbl_num = explicit_tbl_nums[0] if explicit_tbl_nums else 0

    query_surface = " ".join([q, *(str(v or "") for v in (query_variants or [])[:4])])
    q_tokens = {
        t.lower()
        for t in tokenize(query_surface)
        if len(t) >= 3 and t.lower() not in {"single", "pixel", "imaging", "review", "paper", "method"}
    }

    out: list[dict[str, Any]] = []
    for idx, hit in enumerate(hits):
        if idx >= max_docs:
            out.append(hit)
            continue
        meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
        if meta.get("same_source_evidence_bundle"):
            out.append(hit)
            continue
        src_raw = str(meta.get("source_path") or "").strip()
        src = Path(src_raw) if src_raw else None
        if src is None or not src.is_file():
            out.append(hit)
            continue
        try:
            blocks = list(load_source_blocks(src))
            excluded_pages = _excluded_pages_for_markdown(src)
        except Exception:
            out.append(hit)
            continue
        if not blocks:
            out.append(hit)
            continue

        cur_txt_raw = str(hit.get("text") or "").strip()
        cap_m = _STANDALONE_TABLE_CAPTION_RE.match(cur_txt_raw)
        missing_explicit_tbl = any(
            not re.search(rf"(?i)\btable\s*{n}\b", cur_txt_raw) for n in explicit_tbl_nums
        )
        if (
            str(meta.get("structured_kind") or "").strip().lower() in {"table_metric", "table_row"}
            or missing_explicit_tbl
            or ((cap_m or wants_table_query) and cur_txt_raw.count("|") < 6)
        ):
            hint_tbl_num = int(meta.get("table_number") or 0) or (int(cap_m.group(1)) if cap_m else explicit_tbl_num)
            tbl_enriched = _enrich_table_hit_with_section_context(
                {**hit, "meta": {**meta, **({"table_number": hint_tbl_num} if hint_tbl_num > 0 else {})}},
                blocks=blocks,
                excluded_pages=excluded_pages,
                q_tokens=q_tokens,
                requested_table_nums=explicit_tbl_nums,
            )
            if (tbl_enriched.get("meta") or {}).get("whole_table_packed") or str(meta.get("structured_kind") or "").strip().lower() in {"table_metric", "table_row"}:
                out.append(tbl_enriched)
                continue

        primary_blk = _match_primary_block(hit, blocks, excluded_pages)
        if primary_blk is None or not all(primary_blk.get(k) for k in ("block_id", "anchor_id", "page_start")):
            out.append(hit)
            continue

        if not (wants_limits or wants_quant_or_setup or wants_exp_conclusion):
            parent_nb = _find_parent_or_definition_neighbor(
                primary_blk=primary_blk,
                blocks=blocks,
                excluded_pages=excluded_pages,
            )
            if parent_nb is not None:
                base_score = float(hit.get("score") or 1.0)
                p_hit = _block_to_hit(hit, primary_blk, score=base_score)
                nb_hit = _block_to_hit(hit, parent_nb, score=max(0.1, base_score * 0.90))
                bundled_pc = _merge_same_source_answer_hits([p_hit, nb_hit], max_passages=2, passage_char_limit=1150)
                if bundled_pc:
                    m_hit = dict(bundled_pc[0])
                    m_meta = dict(m_hit.get("meta") or {})
                    p_texts = [
                        str(p.get("text") or "").strip()
                        for p in (m_meta.get("source_passages") or [])
                        if isinstance(p, dict) and str(p.get("text") or "").strip()
                    ][:2]
                    if len(p_texts) >= 2:
                        m_meta["ref_show_snippets"] = p_texts
                        m_meta["ref_snippets"] = p_texts
                        m_meta["parent_child_context_bundled"] = True
                        m_hit["meta"] = m_meta
                    out.append(m_hit)
                    continue
            out.append(hit)
            continue

        primary_h_norm = normalize_match_text(str(primary_blk.get("heading_path") or ""))
        primary_raw = str(primary_blk.get("raw_text") or primary_blk.get("text") or "").strip()
        primary_id = str(primary_blk.get("block_id") or "")

        seek_pros_complement = False
        replace_neutral_primary_with_pros = False
        if wants_limits:
            primary_limit_cues = sum(bool(re.search(pat, primary_raw, flags=re.I)) for pat in _LIMIT_CUE_PATTERNS)
            primary_pros_cues = sum(bool(re.search(pat, primary_raw, flags=re.I)) for pat in _PROS_CUE_PATTERNS)
            if primary_limit_cues >= 2 and any(
                k in primary_h_norm for k in ("limitation", "challenge", "conclusion", "discussion")
            ):
                if wants_both_pros_and_cons and primary_pros_cues == 0:
                    seek_pros_complement = True
                else:
                    out.append(hit)
                    continue
            elif wants_both_pros_and_cons and primary_pros_cues == 0 and primary_limit_cues == 0:
                replace_neutral_primary_with_pros = True
        elif wants_exp_conclusion:
            if any(k in primary_h_norm for k in ("conclusion", "discussion", "experiment", "result", "evaluation")):
                out.append(hit)
                continue
        elif wants_quant_or_setup:
            if not any(k in primary_h_norm for k in ("abstract", "introduction")):
                out.append(hit)
                continue

        best_comp: dict[str, Any] | None = None
        best_comp_score = 0.0
        for blk in blocks:
            if not isinstance(blk, dict):
                continue
            bid = str(blk.get("block_id") or "").strip()
            if not bid or bid == primary_id or not blk.get("anchor_id"):
                continue
            p0 = int(blk.get("page_start") or 0)
            if p0 <= 0 or _block_overlaps_excluded_pages(blk, excluded_pages):
                continue
            kind = str(blk.get("kind") or "").strip().lower()
            if kind not in {"paragraph", "list_item"}:
                continue
            raw_txt = str(blk.get("raw_text") or blk.get("text") or "").strip()
            if len(raw_txt) < 70 or len(raw_txt) > 1680:
                continue
            if re.match(r"^\s*\*?\s*(?:fig(?:ure)?\.?|table)\s*\d", raw_txt, flags=re.I):
                continue
            h_path = str(blk.get("heading_path") or "").strip()
            h_norm = normalize_match_text(h_path)
            if _BACKMATTER_SKIP_RE.search(h_norm):
                continue
            # Avoid indirect bibliography referral one-liners like "can be found in Ref. [54]"
            if re.search(r"(?i)\bcan\s+be\s+found\s+in\s+ref\.?\s*\[\d+\]", raw_txt) and len(raw_txt) < 360:
                continue

            sc = 0.0
            if wants_limits and seek_pros_complement:
                if any(k in h_norm for k in ("conclusion", "discussion", "summary", "introduction")):
                    sc += 11.5
                pros_hits = sum(bool(re.search(pat, raw_txt, flags=re.I)) for pat in _PROS_CUE_PATTERNS)
                if pros_hits <= 0:
                    continue
                sc += min(18.0, 5.0 * pros_hits)
            elif wants_limits:
                if any(k in h_norm for k in ("limitation", "challenge", "drawback", "bottleneck", "outlook", "future", "prospect")):
                    sc += 13.5
                elif any(k in h_norm for k in ("conclusion", "discussion", "summary")):
                    sc += 10.5
                elif "abstract" in h_norm:
                    sc -= 6.0
                cue_hits = sum(bool(re.search(pat, raw_txt, flags=re.I)) for pat in _LIMIT_CUE_PATTERNS)
                sc += min(17.5, 4.0 * cue_hits)
                if cue_hits == 0 and not any(k in h_norm for k in ("limitation", "challenge", "conclusion")):
                    continue
            elif wants_exp_conclusion:
                if any(k in h_norm for k in ("conclusion", "summary", "discussion")):
                    sc += 14.0
                elif any(k in h_norm for k in ("experiment", "result", "evaluation", "comparison of experiment")):
                    sc += 11.5
                else:
                    continue
                exp_cues = len(
                    re.findall(
                        r"(?i)\b(?:better|outperform|superior|prefer|suitable|recommend|advantage|noise|sampling|efficiency|quality|robust)\b",
                        raw_txt,
                    )
                )
                sc += min(12.0, 2.2 * exp_cues)
            else:
                if any(k in h_norm for k in ("result", "experiment", "evaluation", "performance", "setup", "method", "discussion")):
                    sc += 9.5
                elif any(k in h_norm for k in ("abstract", "introduction")):
                    sc -= 8.0
                unit_hits = len(_QUANT_UNIT_RE.findall(raw_txt))
                if unit_hits <= 0:
                    continue
                sc += min(15.0, 3.2 * unit_hits)

            if h_norm and h_norm != primary_h_norm:
                sc += 2.5
            blk_tokens = {t.lower() for t in tokenize(f"{h_path} {raw_txt[:600]}") if len(t) >= 3}
            sc += min(10.0, 1.4 * len(q_tokens & blk_tokens))
            if sc > best_comp_score:
                best_comp_score = sc
                best_comp = blk

        if best_comp is None or best_comp_score < 13.5:
            out.append(hit)
            continue

        effective_primary_blk = primary_blk
        if replace_neutral_primary_with_pros:
            best_pros_blk: dict[str, Any] | None = None
            best_pros_score = 0.0
            comp_id = str(best_comp.get("block_id") or "")
            for blk in blocks:
                if not isinstance(blk, dict):
                    continue
                bid = str(blk.get("block_id") or "").strip()
                if not bid or bid in {primary_id, comp_id} or not blk.get("anchor_id"):
                    continue
                p0 = int(blk.get("page_start") or 0)
                if p0 <= 0 or _block_overlaps_excluded_pages(blk, excluded_pages):
                    continue
                if str(blk.get("kind") or "").strip().lower() not in {"paragraph", "list_item"}:
                    continue
                raw_txt = str(blk.get("raw_text") or blk.get("text") or "").strip()
                if len(raw_txt) < 70 or len(raw_txt) > 1680:
                    continue
                h_norm = normalize_match_text(str(blk.get("heading_path") or ""))
                if _BACKMATTER_SKIP_RE.search(h_norm):
                    continue
                pros_hits = sum(bool(re.search(pat, raw_txt, flags=re.I)) for pat in _PROS_CUE_PATTERNS)
                if pros_hits <= 0:
                    continue
                psc = min(18.0, 5.5 * pros_hits) + (10.5 if any(k in h_norm for k in ("conclusion", "discussion", "summary", "introduction")) else 0.0)
                if psc > best_pros_score:
                    best_pros_score = psc
                    best_pros_blk = blk
            if best_pros_blk is not None and best_pros_score >= 13.5:
                effective_primary_blk = best_pros_blk

        base_score = float(hit.get("score") or 1.0)
        primary_hit = _block_to_hit(hit, effective_primary_blk, score=base_score)
        comp_hit = _block_to_hit(hit, best_comp, score=max(0.1, base_score * 0.92))
        bundled = _merge_same_source_answer_hits([primary_hit, comp_hit], max_passages=2, passage_char_limit=1150)
        if bundled:
            merged_hit = dict(bundled[0])
            merged_meta = dict(merged_hit.get("meta") or {})
            passage_texts = [
                str(p.get("text") or "").strip()
                for p in (merged_meta.get("source_passages") or [])
                if isinstance(p, dict) and str(p.get("text") or "").strip()
            ][:2]
            if len(passage_texts) >= 2:
                merged_meta["ref_show_snippets"] = passage_texts
                merged_meta["ref_snippets"] = passage_texts
                merged_hit["meta"] = merged_meta
            out.append(merged_hit)
        else:
            out.append(hit)

    return out
