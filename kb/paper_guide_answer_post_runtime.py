from __future__ import annotations

import re
from pathlib import Path

from kb.paper_guide_citation_surfacing import (
    _drop_paper_guide_locate_only_line_citations,
    _inject_paper_guide_card_citations,
    _inject_paper_guide_focus_citations,
    _promote_paper_guide_numeric_reference_citations,
)
from kb.paper_guide_focus import (
    _extract_bound_paper_figure_caption,
    _extract_bound_paper_method_focus,
    _extract_paper_guide_method_detail_excerpt,
    _extract_paper_guide_method_focus_terms,
    _paper_guide_focus_term_aliases,
    _paper_guide_prompt_requests_component_role_explanation,
    _drop_paper_guide_negative_term_lines,
    _repair_paper_guide_focus_answer_generic,
)
from kb.paper_guide.grounder import (
    _extract_inline_reference_numbers,
    _inject_paper_guide_support_markers,
    _resolve_reference_index_support_from_source,
    _resolve_paper_guide_support_markers,
    _paper_guide_cue_tokens,
)
from kb.paper_guide.router import (
    PaperGuideExactSkillDeps,
    _dispatch_paper_guide_exact_support_skill,
    _resolve_paper_guide_intent,
)
from kb.paper_guide_postprocess import _sanitize_paper_guide_answer_for_user
from kb.paper_guide_provenance import _resolve_paper_guide_md_path
from kb.paper_guide_provenance import _extract_figure_number
from kb.paper_guide_doc_map import (
    _paper_guide_prompt_requests_focused_reading_path,
    _select_focused_doc_map_records,
)
from kb.paper_guide_retrieval_runtime import (
    _extract_paper_guide_local_citation_lookup_refs,
    _focus_citation_fragment_for_refs,
    _paper_guide_citation_lookup_fragments,
    _paper_guide_citation_lookup_query_tokens,
    _paper_guide_citation_lookup_signal_score,
    _paper_guide_prompt_prefers_single_reference,
    _select_primary_refs_for_prompt,
    _select_paper_guide_local_citation_lookup_refs,
    _paper_guide_targeted_source_block_hits,
)
from kb.paper_guide_prompting import (
    _paper_guide_prompt_requests_doc_map,
    _paper_guide_prompt_requests_exact_method_support,
    _paper_guide_prompt_requests_naive_source_trace,
    _requested_figure_number,
)
from kb.paper_guide_structured_index_runtime import (
    extract_figure_scope_from_text,
    filter_figure_index_rows,
    load_paper_guide_equation_index,
    load_paper_guide_figure_index,
    load_paper_guide_reference_index,
    normalize_figure_scope,
)
from kb.paper_guide_target_scope import _extract_prompt_panel_letters
from kb.inpaper_citation_grounding import parse_ref_num_set
from kb.equation_tags import requested_equation_tags
from kb.source_blocks import extract_equation_number, load_source_blocks, normalize_inline_markdown

_PAPER_GUIDE_LOCATE_ONLY_DROP_FAMILIES = {
    "method",
    "reproduce",
    "equation",
    "figure_walkthrough",
    "box_only",
    "discussion_only",
}


def _strip_method_focus_contradictions(answer: str, *, prompt: str = "") -> str:
    text = str(answer or "").strip()
    if (not text) or ("Implementation detail:" not in text):
        return text
    focus_terms = _extract_paper_guide_method_focus_terms(prompt)
    if not focus_terms:
        return text
    detail_lines = [
        str(m.group(1) or "").strip()
        for m in re.finditer(r"(?im)^Implementation detail:\s*(.+)$", text)
    ]
    detail_probe = "\n".join(line for line in detail_lines if line)
    if not detail_probe:
        return text
    supported_terms = [
        term
        for term in focus_terms
        if str(term or "").strip() and str(term).lower() in detail_probe.lower()
    ]
    if not supported_terms:
        return text
    return _drop_paper_guide_negative_term_lines(
        text,
        focus_terms=supported_terms,
    )


def _surface_plain_text_box_formula(answer: str, *, support_resolution: list[dict]) -> str:
    text = str(answer or "").strip()
    if not text:
        return text
    if "k log(n/k)" in text.lower() or "m >= o(k log(n/k))" in text.lower():
        return text
    formula_source = text
    for rec in list(support_resolution or []):
        if not isinstance(rec, dict):
            continue
        locate_anchor = str(rec.get("locate_anchor") or "").strip()
        if locate_anchor:
            formula_source = locate_anchor
            break
    plain = str(formula_source or "")
    plain = plain.replace("\\ge", ">=").replace("\\log", "log")
    plain = re.sub(r"\$+", "", plain)
    plain = re.sub(r"\s+", " ", plain).strip()
    match = re.search(r"(?i)(m\s*>=\s*o\(\s*k\s*log\s*\(\s*n\s*/\s*k\s*\)\s*\))", plain)
    if not match:
        return text
    return f"{text}\n\nPlain-text condition: {match.group(1)}."


def _ground_paper_guide_answer_support(
    answer: str,
    *,
    support_slots: list[dict],
    prompt_family: str = "",
    db_dir: Path | None = None,
    max_injections: int = 8,
) -> tuple[str, list[dict]]:
    text = _inject_paper_guide_support_markers(
        answer,
        support_slots=support_slots,
        prompt_family=prompt_family,
        max_injections=max_injections,
    )
    return _resolve_paper_guide_support_markers(
        text,
        support_slots=support_slots,
        prompt_family=prompt_family,
        db_dir=db_dir,
    )


def _repair_reconstruction_method_taxonomy_answer(
    answer: str,
    *,
    prompt: str = "",
    prompt_family: str = "",
) -> str:
    text = str(answer or "").strip()
    if not text:
        return text
    family = str(prompt_family or "").strip().lower()
    q = str(prompt or "").strip().lower()
    asks_reconstruction_tradeoff = bool(
        (
            ("重建" in q and "方法" in q)
            or re.search(r"\breconstruction\s+(?:method|methods|algorithm|algorithms|strateg(?:y|ies))\b", q)
        )
        and (
            "优缺点" in q
            or "适用场景" in q
            or re.search(r"\b(?:strength|weakness|advantage|disadvantage|trade[- ]?off|when to use)\b", q)
        )
    )
    if family != "strength_limits" or not asks_reconstruction_tradeoff:
        return text
    low = text.lower()
    has_basis_pursuit_third_class = (
        ("basis pursuit" in low)
        or ("基追踪" in text)
        or ("稀疏表示" in text)
    )
    has_adaptive_subset_third_class = bool(
        ("自适应" in text)
        or ("子集采样" in text)
        or ("进化式" in text)
        or re.search(r"\b(?:adaptive|subset|evolutionary)\b", low)
    )
    if not (
        has_basis_pursuit_third_class
        or has_adaptive_subset_third_class
        or "三类主流重建方法" in text
    ):
        return text
    lines = text.splitlines()
    third_start = -1
    for idx, line in enumerate(lines):
        if re.match(
            r"\s*3\.\s+\*\*.*(?:basis pursuit|基追踪|稀疏表示|自适应|子集采样|进化式|adaptive|subset|evolutionary)",
            line,
            flags=re.IGNORECASE,
        ):
            third_start = idx
            break
    if third_start < 0:
        repaired = re.sub(r"明确(?:提到|区分)(?:了)?三类主流重建方法", "主要涉及两类主流重建策略", text)
        repaired = repaired.replace("三类主流重建方法", "两类主流重建策略")
        return repaired

    third_end = len(lines)
    for idx in range(third_start + 1, len(lines)):
        line = str(lines[idx] or "").strip()
        if line.startswith(">") or re.match(r"\s*\d+\.\s+\*\*", line):
            third_end = idx
            break

    if has_adaptive_subset_third_class and not has_basis_pursuit_third_class:
        folded = (
            " - **补充策略说明**：自适应/子集采样更适合作为采样加速或先验利用策略，"
            "不作为与结构化基快速重建、压缩感知优化重建并列的第三个顶层重建范式；"
            "它的价值在于减少测量次数或利用时序/先验信息，但适用性依赖场景与先验质量。"
        )
    else:
        folded = (
            " - **子方法说明**：基追踪（basis pursuit）/ wavelet 稀疏组合属于压缩感知优化重建中的 "
            "$\\ell_1$ 最小化类方法，不作为与前两类并列的第三个顶层范式；文中指出它可通过凸优化求解，"
            "但仍有不可忽略的计算负担。"
        )
    repaired_lines = lines[:third_start] + [folded] + lines[third_end:]
    repaired = "\n".join(repaired_lines).strip()
    repaired = re.sub(r"明确(?:提到|区分)(?:了)?三类主流重建方法", "主要涉及两类主流重建策略", repaired)
    repaired = repaired.replace("三类主流重建方法", "两类主流重建策略")
    repaired = re.sub(r"文中未明确(?:给出|列出)[“\"]?三类[”\"]?(?:方法)?", "文中未明确列出三类以上独立重建方法", repaired)
    repaired = repaired.replace("上述分类基于其描述的策略本质（快速算法 vs 优化重建 vs 稀疏基追踪）", "上述分类基于其描述的两条主要策略路径")
    return repaired


def _soften_baseline_reproduction_inference(answer: str, *, prompt: str = "") -> str:
    text = str(answer or "").strip()
    if not text:
        return text
    q = str(prompt or "").strip().lower()
    if not (
        "baseline" in q
        or "复现" in q
        or re.search(r"\breproduc(?:e|tion)|replicate\b", q)
    ):
        return text
    text = re.sub(
        r"作者建议的最基础\s*baseline\s*复现路线是[:：]",
        "文中没有直接给出“复现 baseline”的逐步操作清单；如果按文中原理归纳，一个最基础 baseline 可以是：",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"该路线源于\s*Duarte\s*等人在\s*Rice University\s*的开创性工作，并被本文明确列为最常见且基础的压缩感知单像素成像实现范式。",
        "需要注意：这是基于文中原理和引用工作归纳出的复现路线，不是作者逐条给出的实验操作建议。",
        text,
        flags=re.IGNORECASE,
    )
    text = text.replace(
        "隐式推荐此三步为最基础 baseline",
        "可将这三步作为一个基础 baseline",
    )
    text = text.replace(
        "作者虽未明说“建议路线”",
        "文中虽未直接给出“建议路线”",
    )
    return text


def _ensure_refocus_mechanism_terms(
    answer: str,
    *,
    prompt: str,
    evidence_parts: list[str],
) -> str:
    text = str(answer or "").strip()
    q = str(prompt or "").strip()
    if not text or not re.search(
        r"\b(?:refocus|refocusing|out[ -]of[ -]focus)\b|重聚焦|重新对焦|离焦.{0,8}对焦",
        q,
        flags=re.I,
    ):
        return text
    evidence = " ".join(str(part or "") for part in evidence_parts if str(part or "").strip())
    if not (
        re.search(r"\btwo steps?\b", evidence, flags=re.I)
        and re.search(r"\bray[ -]tracing\b", evidence, flags=re.I)
        and re.search(r"\bwave propagation\b", evidence, flags=re.I)
    ):
        return text
    if re.search(r"\bray[ -]tracing\b", text, flags=re.I) and re.search(
        r"\bwave propagation\b",
        text,
        flags=re.I,
    ):
        return text
    if re.search(r"[\u4e00-\u9fff]", q):
        anchor = "原文把数字重聚焦明确分为 two steps：先用 ray tracing 重建光子轨迹，再用 wave propagation 反演衍射传播。"
    else:
        anchor = "The paper defines digital refocusing in two steps: ray tracing reconstructs photon trajectories, then wave propagation reverses diffraction."
    paragraphs = text.split("\n\n", 1)
    if len(paragraphs) == 1:
        return f"{text}\n\n{anchor}"
    return f"{paragraphs[0]}\n\n{anchor}\n\n{paragraphs[1]}"


def _iter_component_role_answer_lines(answer_text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw_line in str(answer_text or "").splitlines():
        bullet = re.sub(r"^\s*[-*]\s+", "", str(raw_line or "").strip()).strip()
        if not bullet or bullet.lower().startswith("from the retrieved method evidence"):
            continue
        key = bullet.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(bullet)
    return out


def _select_component_role_answer_line(answer_text: str, *, term: str) -> str:
    aliases = _paper_guide_focus_term_aliases(term)
    if not aliases:
        return ""
    candidates: list[str] = []
    for line in _iter_component_role_answer_lines(answer_text):
        low = line.lower()
        if any(alias in low for alias in aliases):
            candidates.append(line)
    if candidates:
        candidates.sort(key=lambda item: len(item), reverse=True)
        return candidates[0]
    return ""


def _split_component_role_anchor_candidates(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", normalize_inline_markdown(str(text or "")).strip())
    if not clean:
        return []
    parts = [
        str(part or "").strip()
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", clean)
        if str(part or "").strip()
    ]
    if not parts:
        return [clean]
    windows: list[str] = []
    for idx, part in enumerate(parts):
        windows.append(part)
        if idx + 1 < len(parts):
            windows.append(f"{part} {parts[idx + 1]}".strip())
    return windows


def _score_component_role_anchor(candidate: str, *, term: str) -> float:
    low = str(candidate or "").strip().lower()
    if not low:
        return float("-inf")
    aliases = _paper_guide_focus_term_aliases(term)
    score = 0.0
    if any(alias in low for alias in aliases):
        score += 3.0
    term_low = str(term or "").strip().lower()
    if term_low == "rvt":
        if "radial variance transform" in low:
            score += 3.0
        if "intensity-only map" in low:
            score += 4.0
        if "local degree of symmetry" in low or "radial symmetry" in low:
            score += 3.0
        if "registration" in low:
            score += 0.8
    elif term_low == "apr":
        if "phase correlation" in low or "phase-correlation" in low:
            score += 4.0
        if "image registration" in low:
            score += 2.5
        if "shift vectors" in low:
            score += 3.0
        if "applied back" in low or "original iism" in low or "prior to summation" in low:
            score += 2.2
    score -= min(1.2, 0.002 * float(len(low)))
    return score


def _select_component_role_locate_anchor(block_text: str, *, term: str) -> str:
    candidates = _split_component_role_anchor_candidates(block_text)
    if not candidates:
        return ""
    best = ""
    best_score = float("-inf")
    for candidate in candidates:
        score = _score_component_role_anchor(candidate, term=term)
        if score > best_score:
            best = candidate
            best_score = score
    if best_score > float("-inf"):
        return best[:900]
    return normalize_inline_markdown(str(block_text or "").strip())[:900]


def _resolve_component_role_support_from_source(
    source_path: str,
    *,
    prompt: str,
    answer_text: str,
    db_dir: Path | None,
) -> list[dict]:
    src = str(source_path or "").strip()
    if not src:
        return []
    focus_terms = _extract_paper_guide_method_focus_terms(prompt)
    if not focus_terms:
        return []
    md_path = _resolve_paper_guide_md_path(src, db_dir=db_dir)
    if not isinstance(md_path, Path) or (not md_path.exists()):
        return []
    try:
        blocks = list(load_source_blocks(md_path) or [])
    except Exception:
        blocks = []
    if not blocks:
        return []

    out: list[dict] = []
    used_segments: set[str] = set()
    for term in focus_terms[:4]:
        answer_line = _select_component_role_answer_line(answer_text, term=term)
        if not answer_line:
            continue
        aliases = _paper_guide_focus_term_aliases(term)
        best_block: dict | None = None
        best_anchor = ""
        best_score = float("-inf")
        term_low = str(term or "").strip().lower()
        answer_low = answer_line.lower()
        for block in blocks:
            if not isinstance(block, dict):
                continue
            kind = str(block.get("kind") or "").strip().lower()
            if kind not in {"paragraph", "list_item", "blockquote"}:
                continue
            raw_text = str(block.get("raw_text") or block.get("text") or "").strip()
            if not raw_text:
                continue
            block_text = normalize_inline_markdown(raw_text)
            low_text = block_text.lower()
            heading_path = str(block.get("heading_path") or "").strip()
            low_heading = heading_path.lower()
            if not any(alias in low_text or alias in low_heading for alias in aliases):
                continue
            anchor = _select_component_role_locate_anchor(block_text, term=term)
            low_anchor = anchor.lower()
            score = 0.0
            if any(alias in low_heading for alias in aliases):
                score += 3.0
            if any(alias in low_text for alias in aliases):
                score += 2.4
            score += 0.6 * float(len([tok for tok in _paper_guide_cue_tokens(answer_low) if tok in low_text]))
            score += _score_component_role_anchor(anchor, term=term)
            if "data analysis" in low_heading:
                score += 1.0
            if term_low == "rvt":
                if "radial variance transform" in low_heading:
                    score += 1.5
                if "intensity-only map" in low_text:
                    score += 1.6
            elif term_low == "apr":
                if "adaptive pixel-reassignment" in low_heading or "(apr)" in low_heading:
                    score += 1.8
                if "shift vectors" in low_text and "original iism" in low_text:
                    score += 1.6
            if score > best_score:
                best_block = block
                best_anchor = anchor
                best_score = score
        if not isinstance(best_block, dict) or not best_anchor:
            continue
        seg_key = answer_line.lower()
        if seg_key in used_segments:
            continue
        used_segments.add(seg_key)
        out.append(
            {
                "source_path": src,
                "block_id": str(best_block.get("block_id") or "").strip(),
                "anchor_id": str(best_block.get("anchor_id") or "").strip(),
                "heading_path": str(best_block.get("heading_path") or "").strip(),
                "locate_anchor": str(best_anchor or "").strip(),
                "claim_type": "method_detail",
                "cite_policy": "locate_only",
                "segment_text": answer_line,
                "segment_index": -1,
            }
        )
    return out


def _merge_support_resolution_by_segment_text(
    existing: list[dict] | None,
    incoming: list[dict] | None,
) -> list[dict]:
    resolved = [dict(item) for item in list(incoming or []) if isinstance(item, dict)]
    if not resolved:
        return [dict(item) for item in list(existing or []) if isinstance(item, dict)]
    incoming_norms = {
        re.sub(r"\s+", " ", str(item.get("segment_text") or "").strip()).lower()
        for item in resolved
        if str(item.get("segment_text") or "").strip()
    }
    out: list[dict] = []
    for item in list(existing or []):
        if not isinstance(item, dict):
            continue
        norm = re.sub(r"\s+", " ", str(item.get("segment_text") or "").strip()).lower()
        if norm and norm in incoming_norms:
            continue
        out.append(dict(item))
    out.extend(resolved)
    return out


def _resolve_doc_map_records_from_source(
    source_path: str,
    *,
    prompt: str,
    db_dir: Path | None,
    max_items: int = 16,
) -> list[dict]:
    src = str(source_path or "").strip()
    if not src:
        return []
    md_path = _resolve_paper_guide_md_path(src, db_dir=db_dir)
    if not isinstance(md_path, Path) or (not md_path.exists()):
        return []
    try:
        blocks = list(load_source_blocks(md_path) or [])
    except Exception:
        blocks = []
    if not blocks:
        return []

    try:
        limit = max(4, int(max_items))
    except Exception:
        limit = 16

    heading_bad_re = re.compile(
        r"(?i)\b(references?|bibliography|works?\s+cited|appendi(?:x|ces)|supplementary|acknowledg(e)?ments?)\b"
    )
    wants_refs = bool(re.search(r"(?i)(reference|references|bibliography|cite|citation|参考文献|引用)", str(prompt or "")))

    def pick_anchor(raw_text: str) -> str:
        raw = str(raw_text or "").strip()
        if not raw:
            return ""
        clean = normalize_inline_markdown(raw)
        clean = re.sub(r"\s+", " ", clean).strip()
        if len(clean) < 40:
            return ""
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])|(?<=[.!?])\s+(?=[\"'(])", clean)
        parts = [p.strip() for p in parts if p.strip()]
        for p in parts[:8]:
            if len(p) < 45:
                continue
            if len(p) > 260:
                continue
            return p
        return clean[:220].rstrip(".") + ("." if clean and clean[-1].isalnum() else "")

    out: list[dict] = []
    seen_heading: set[str] = set()
    for block in blocks:
        if not isinstance(block, dict):
            continue
        heading_path = str(block.get("heading_path") or "").strip()
        if not heading_path:
            continue
        heading_key = heading_path.lower()
        if heading_key in seen_heading:
            continue
        if (not wants_refs) and heading_bad_re.search(heading_path):
            continue
        kind = str(block.get("kind") or "").strip().lower()
        if kind not in {"paragraph", "list_item", "blockquote"}:
            continue
        text = str(block.get("raw_text") or block.get("text") or "").strip()
        if not text:
            continue
        anchor = pick_anchor(text)
        if not anchor:
            continue
        seen_heading.add(heading_key)
        out.append(
            {
                "source_path": src,
                "block_id": str(block.get("block_id") or "").strip(),
                "anchor_id": str(block.get("anchor_id") or "").strip(),
                "heading_path": heading_path,
                "locate_anchor": anchor,
                "claim_type": "doc_map",
                "cite_policy": "locate_only",
                "segment_text": anchor,
                "segment_index": -1,
            }
        )
        if len(out) >= limit:
            break
    return out


def _leading_inline_heading_label(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    patterns = (
        r"^\s*\*\*\s*([^*\n]{3,80}?)\s*\.\s*\*\*",
        r"^\s*__\s*([^_\n]{3,80}?)\s*\.\s*__",
        r"^\s*([A-Z][A-Za-z0-9][A-Za-z0-9 /\-]{2,60}?)\.\s+(?:The|We|In|Using|After|As|This)\b",
    )
    for pattern in patterns:
        m = re.match(pattern, raw)
        if not m:
            continue
        label = str(m.group(1) or "").strip(" .:;-")
        if len(label) < 3:
            continue
        return label
    return ""


def _resolve_exact_method_support_from_source(
    source_path: str,
    *,
    prompt: str,
    db_dir: Path | None,
) -> dict:
    src = str(source_path or "").strip()
    if not src:
        return {}
    md_path = _resolve_paper_guide_md_path(src, db_dir=db_dir)
    if not isinstance(md_path, Path) or (not md_path.exists()):
        return {}
    try:
        blocks = load_source_blocks(md_path)
    except Exception:
        blocks = []
    if not blocks:
        return {}
    focus_terms = _extract_paper_guide_method_focus_terms(prompt)
    low_prompt = str(prompt or "").strip().lower()
    exact_cues = [
        cue
        for cue in ("original iism dataset", "applied back", "reapplied", "re-applied", "shift vectors")
        if cue in low_prompt
    ]
    detail_patterns: dict[str, tuple[str, ...]] = {
        "framework": ("framework", "pytorch", "tensorflow", "keras"),
        "optimizer": ("optimizer", "adam", "adamw", "sgd"),
        "learning_rate": ("learning rate", "lr"),
        "batch_size": ("batch size",),
        "iterations": ("iterations", "iteration", "epochs", "epoch"),
        "rays": ("rays",),
        "beat_frequency": ("beat frequency",),
        "sampling_rate": ("sampling rate", "data acquisition card", "sampling", "dac"),
    }
    requested_detail_keys = {
        name
        for name, patterns in detail_patterns.items()
        if any(str(pattern or "").strip() and str(pattern).lower() in low_prompt for pattern in patterns)
    }

    # Generic training/implementation-detail prompts (PyTorch/optimizer/batch size/iterations/etc.).
    wants_phrases: list[str] = []
    for phrase in (
        "implementation details",
        "network training",
        "training",
        "optimizer",
        "adam",
        "pytorch",
        "learning rate",
        "batch size",
        "iterations",
        "epochs",
        "epoch",
        "rays",
        "learning rate",
        "beat frequency",
        "sampling rate",
        "data acquisition card",
    ):
        if phrase in low_prompt:
            wants_phrases.append(phrase)
    cue_tokens = [tok for tok in _paper_guide_cue_tokens(prompt) if tok and len(tok) >= 3]

    def _candidate_sentences(text: str) -> list[str]:
        raw = " ".join(str(text or "").replace("\r\n", "\n").replace("\r", "\n").split())
        if not raw:
            return []
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])|(?<=\])\s+(?=[A-Z])", raw)
        out: list[str] = []
        for part in parts:
            s = str(part or "").strip()
            if len(s) < 28:
                continue
            if len(s) > 620:
                s = s[:620].rsplit(" ", 1)[0].strip()
            out.append(s)
        return out or [raw[:620]]

    best_record: dict = {}
    best_score = float("-inf")
    for block in list(blocks or []):
        if not isinstance(block, dict):
            continue
        kind = str(block.get("kind") or "").strip().lower()
        if kind not in {"paragraph", "list_item", "blockquote"}:
            continue
        text = str(block.get("raw_text") or block.get("text") or "").strip()
        if not text:
            continue
        text_low = text.lower()
        # Skip obvious author/affiliation lines unless explicitly requested.
        if ("@" in text) and not any(k in low_prompt for k in ("email", "author", "affiliation")):
            if not re.search(r"\bwe\b|\bimplement\b|\btrain\b|\boptimizer\b|\bbatch\b|\biterations?\b", text_low):
                continue

        heading_path = str(block.get("heading_path") or "").strip()
        inline_heading = _leading_inline_heading_label(text)
        inline_heading_low = inline_heading.lower()
        if inline_heading and inline_heading_low not in heading_path.lower():
            if inline_heading_low in low_prompt:
                heading_path = f"{heading_path} / {inline_heading}" if heading_path else inline_heading
        heading_low = heading_path.lower()

        # iISM/APR exact-support prompts: keep the old focused-excerpt behavior.
        if exact_cues:
            excerpt = _extract_paper_guide_method_detail_excerpt(text, focus_terms=focus_terms)
            if not excerpt:
                continue
            low = excerpt.lower()
            score = 0.0
            matched_terms = [term for term in focus_terms if term and term.lower() in low]
            score += min(6.0, 1.15 * float(len(matched_terms)))
            if "shift vectors" in low:
                score += 2.0
            if "original iism dataset" in low:
                score += 8.0
            if "applied back" in low:
                score += 4.6
            if re.search(r"\bre-?appl(?:y|ied)\b", low):
                score += 2.2
            if re.search(r"\bappl(?:ied|y)\b", low) and "original iism" in low:
                score += 3.2
            if "results" in heading_low and ("original iism dataset" in low or "applied back" in low):
                score += 2.4
            if ("materials and methods" in heading_low or heading_low.startswith("methods")) and "original iism dataset" not in low:
                score -= 1.2
            if all(cue not in low for cue in exact_cues):
                score -= 4.0
            if score > best_score:
                best_score = score
                best_record = {
                    "source_path": src,
                    "block_id": str(block.get("block_id") or "").strip(),
                    "anchor_id": str(block.get("anchor_id") or "").strip(),
                    "heading_path": heading_path,
                    "locate_anchor": excerpt,
                    "claim_type": "method_detail",
                    "cite_policy": "locate_only",
                    "segment_text": excerpt,
                }
            continue

        # Generic method-detail selection: score headings + cue overlap + prompt-specific phrases,
        # then pick the best matching sentence within that block.
        heading_boost = 0.0
        if "implementation details" in heading_low:
            heading_boost += 14.0
        if "experimental setup" in heading_low or "experiments" in heading_low:
            heading_boost += 6.0
        if heading_low.startswith("methods") or " / 3. method" in heading_low or " / method" in heading_low:
            heading_boost += 3.0
        if "abstract" in heading_low or "references" in heading_low:
            heading_boost -= 6.0

        shared = [tok for tok in cue_tokens if tok in text_low or tok in heading_low]
        token_score = min(16.0, 1.7 * float(len(shared)))

        phrase_score = 0.0
        for phrase in wants_phrases:
            if phrase and phrase in text_low:
                phrase_score += 6.0
        if ("batch size" in low_prompt) and ("batch size" in text_low):
            phrase_score += 10.0
        if ("iterations" in low_prompt) and ("iterations" in text_low):
            phrase_score += 10.0
        if ("rays" in low_prompt) and ("rays" in text_low):
            phrase_score += 6.0
        if ("pytorch" in low_prompt) and ("pytorch" in text_low):
            phrase_score += 8.0
        if ("adam" in low_prompt) and ("adam" in text_low):
            phrase_score += 7.0
        if ("learning rate" in low_prompt) and ("learning rate" in text_low):
            phrase_score += 10.0
        if ("beat frequency" in low_prompt) and ("beat frequency" in text_low):
            phrase_score += 10.0
        if ("sampling rate" in low_prompt) and ("sampling rate" in text_low):
            phrase_score += 10.0
        if ("data acquisition card" in low_prompt) and ("data acquisition card" in text_low):
            phrase_score += 8.0

        sentence_records: list[tuple[float, int, str, set[str]]] = []
        for sent_idx, sent in enumerate(_candidate_sentences(text)):
            sent_low = sent.lower()
            coverage = {
                name
                for name in requested_detail_keys
                if any(str(pattern).lower() in sent_low for pattern in detail_patterns.get(name, ()))
            }
            s = 0.0
            if ("batch size" in low_prompt) and ("batch size" in sent_low):
                s += 10.0
            if ("iterations" in low_prompt) and ("iterations" in sent_low):
                s += 10.0
            if ("rays" in low_prompt) and ("rays" in sent_low):
                s += 6.0
            if ("learning rate" in low_prompt) and ("learning rate" in sent_low):
                s += 10.0
            if ("beat frequency" in low_prompt) and ("beat frequency" in sent_low):
                s += 10.0
            if ("sampling rate" in low_prompt) and ("sampling rate" in sent_low):
                s += 10.0
            if ("data acquisition card" in low_prompt) and ("data acquisition card" in sent_low):
                s += 8.0
            s += min(10.0, 1.3 * float(len([tok for tok in cue_tokens if tok in sent_low])))
            s += max(0.0, 4.0 - (0.004 * float(len(sent))))
            if coverage:
                s += 6.0 * float(len(coverage))
            sentence_records.append((s, sent_idx, sent, coverage))

        best_sent = ""
        best_sent_score = float("-inf")
        covered_details: set[str] = set()
        if requested_detail_keys and sentence_records:
            selected_records: list[tuple[float, int, str, set[str]]] = []
            remaining = list(sentence_records)
            while remaining and len(selected_records) < 3:
                best_choice = None
                best_choice_score = float("-inf")
                for rec in remaining:
                    base_score, sent_idx, _sent, coverage = rec
                    novelty = len(set(coverage).difference(covered_details))
                    score_adj = float(base_score) + (8.0 * float(novelty))
                    if score_adj > best_choice_score:
                        best_choice_score = score_adj
                        best_choice = rec
                if best_choice is None:
                    break
                remaining.remove(best_choice)
                selected_records.append(best_choice)
                covered_details.update(set(best_choice[3]))
                if covered_details.issuperset(requested_detail_keys):
                    break
            selected_records.sort(key=lambda item: item[1])
            best_sent = " ".join(str(item[2] or "").strip() for item in selected_records if str(item[2] or "").strip()).strip()
            best_sent_score = float(sum(float(item[0]) for item in selected_records)) + (6.0 * float(len(covered_details)))
        else:
            for sent_score, _sent_idx, sent, coverage in sentence_records:
                if sent_score > best_sent_score:
                    best_sent_score = sent_score
                    best_sent = sent
                    covered_details = set(coverage)
        if not best_sent:
            continue

        coverage_bonus = 0.0
        if requested_detail_keys:
            missing_count = max(0, len(requested_detail_keys) - len(covered_details))
            coverage_bonus += 6.0 * float(len(covered_details))
            coverage_bonus -= 3.0 * float(missing_count)

        score = heading_boost + token_score + phrase_score + best_sent_score + coverage_bonus
        if score > best_score:
            best_score = score
            best_record = {
                "source_path": src,
                "block_id": str(block.get("block_id") or "").strip(),
                "anchor_id": str(block.get("anchor_id") or "").strip(),
                "heading_path": heading_path,
                "locate_anchor": best_sent,
                "claim_type": "method_detail",
                "cite_policy": "locate_only",
                "segment_text": best_sent,
            }
    return best_record


def _extract_exact_method_support_from_source(
    source_path: str,
    *,
    prompt: str,
    db_dir: Path | None,
) -> str:
    rec = _resolve_exact_method_support_from_source(
        source_path,
        prompt=prompt,
        db_dir=db_dir,
    )
    return str(rec.get("locate_anchor") or "").strip()


def _paper_guide_block_lookup(blocks: list[dict] | None) -> tuple[dict[str, dict], dict[str, int]]:
    block_lookup: dict[str, dict] = {}
    block_index: dict[str, int] = {}
    for idx, block in enumerate(list(blocks or [])):
        if not isinstance(block, dict):
            continue
        block_id = str(block.get("block_id") or "").strip()
        if not block_id:
            continue
        block_lookup[block_id] = block
        block_index[block_id] = idx
    return block_lookup, block_index


def _select_exact_equation_index_entry(
    entries: list[dict],
    *,
    equation_number: int,
    cue_tokens: list[str],
) -> dict:
    best: dict = {}
    best_score = float("-inf")
    for raw in list(entries or []):
        if not isinstance(raw, dict):
            continue
        try:
            entry_number = int(raw.get("equation_number") or 0)
        except Exception:
            entry_number = 0
        if (entry_number != int(equation_number)
                or (raw.get("equation_tag") and str(raw["equation_tag"]) != str(equation_number))):
            continue
        heading_low = str(raw.get("heading_path") or "").strip().lower()
        equation_low = str(raw.get("equation_markdown") or "").strip().lower()
        before_low = str(raw.get("context_before") or "").strip().lower()
        after_low = str(raw.get("context_after") or "").strip().lower()
        score = 16.0
        if str(raw.get("block_id") or "").strip():
            score += 6.0
        if str(raw.get("anchor_id") or "").strip():
            score += 2.0
        if f"\\tag{{{int(equation_number)}}}" in equation_low:
            score += 6.0
        if any(token in heading_low for token in ("method", "background", "equation", "formula", "derivation")):
            score += 3.0
        if cue_tokens:
            score += min(
                8.0,
                1.6 * float(len([tok for tok in cue_tokens if tok in equation_low or tok in before_low or tok in after_low or tok in heading_low])),
            )
        if score > best_score:
            best_score = score
            best = dict(raw)
    return best


def _select_exact_figure_index_entry(
    entries: list[dict],
    *,
    figure_number: int,
    figure_scope: str = "main",
) -> dict:
    best: dict = {}
    best_score = float("-inf")
    for raw in filter_figure_index_rows(
        entries,
        figure_number=figure_number,
        figure_scope=figure_scope,
    ):
        if not isinstance(raw, dict):
            continue
        try:
            entry_number = int(raw.get("paper_figure_number") or raw.get("fig_no") or 0)
        except Exception:
            entry_number = 0
        if entry_number != int(figure_number):
            continue
        score = 12.0
        if str(raw.get("caption_block_id") or "").strip():
            score += 8.0
        if str(raw.get("figure_block_id") or "").strip():
            score += 4.0
        if str(raw.get("heading_path") or "").strip():
            score += 2.0
        if str(raw.get("locate_anchor") or raw.get("caption") or "").strip():
            score += 2.0
        if score > best_score:
            best_score = score
            best = dict(raw)
    return best


def _collect_linked_figure_caption_blocks(
    blocks: list[dict],
    *,
    figure_block_id: str = "",
    caption_block_id: str = "",
) -> list[dict]:
    figure_id = str(figure_block_id or "").strip()
    caption_id = str(caption_block_id or "").strip()
    rows: list[dict] = []
    seen: set[str] = set()

    def _add(block: dict) -> None:
        if not isinstance(block, dict):
            return
        block_id = str(block.get("block_id") or "").strip()
        if (not block_id) or (block_id in seen):
            return
        seen.add(block_id)
        rows.append(block)

    if figure_id:
        linked = [
            block
            for block in list(blocks or [])
            if isinstance(block, dict)
            and str(block.get("linked_figure_block_id") or "").strip() == figure_id
            and str(block.get("figure_role") or "").strip().lower() in {"caption", "caption_continuation"}
        ]
        linked.sort(key=lambda block: int(block.get("order_index") or 0))
        for block in linked:
            _add(block)

    if caption_id:
        direct = next(
            (
                block
                for block in list(blocks or [])
                if isinstance(block, dict) and str(block.get("block_id") or "").strip() == caption_id
            ),
            None,
        )
        if isinstance(direct, dict):
            _add(direct)

    rows.sort(key=lambda block: int(block.get("order_index") or 0))
    return rows


def _paper_guide_prompt_requests_exact_equation_support(prompt: str) -> bool:
    q = str(prompt or "").strip()
    if not q:
        return False
    has_equation_marker = bool(
        re.search(r"(?i)\b(?:equation|eq\.?|formula)\b", q) or ("公式" in q) or ("方程" in q)
    )
    if not has_equation_marker:
        return False
    if requested_equation_tags(q) or extract_equation_number(q) > 0:
        return True
    return bool(
        re.search(
            r"(?i)(?:\bvariable(?:s)?\b|\bdefine(?:s|d)?\b|\bdefinition\b|\bdenote(?:s|d)?\b|\brepresent(?:s|ed)?\b|"
            r"\bwhat\s+does\b|\bpoint\s+me\s+to\b|\bexact\s+supporting\s+part\b|\bexact\s+supporting\s+sentence\b|"
            r"\u53d8\u91cf|\u7b26\u53f7|\u5b9a\u4e49|\u539f\u6587|\u652f\u6301|\u54ea\u91cc)",
            q,
        )
    )


def _looks_like_equation_explanation_block(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return False
    plain = normalize_inline_markdown(raw)
    low = plain.lower()
    if low.startswith("where "):
        return True
    signal_score = 0
    if "where " in low:
        signal_score += 1
    if any(token in low for token in ("denotes", "represents", "is defined as", "near and far bounds")):
        signal_score += 1
    if len(re.findall(r"\$[^$]{1,120}\$", raw)) >= 2:
        signal_score += 1
    if re.search(r"(?i)\b(?:variable|variables|symbol|symbols|parameter|parameters)\b", plain):
        signal_score += 1
    return signal_score >= 2


def _resolve_exact_equation_support_from_source(
    source_path: str,
    *,
    prompt: str,
    db_dir: Path | None,
) -> dict:
    src = str(source_path or "").strip()
    q = str(prompt or "").strip()
    if (not src) or (not q):
        return {}
    tags = requested_equation_tags(q)
    if len(tags) > 1:
        # A single-equation answer cannot explain a requested comparison.
        return {}
    tag = next(iter(tags), "")
    compound = bool(tag and not tag.isdecimal())
    equation_number = int(tag) if tag.isdecimal() else (0 if compound else int(extract_equation_number(q) or 0))
    if not compound and equation_number <= 0:
        return {}

    md_path = _resolve_paper_guide_md_path(src, db_dir=db_dir)
    if not isinstance(md_path, Path) or (not md_path.exists()):
        return {}
    try:
        blocks = list(load_source_blocks(md_path) or [])
    except Exception:
        blocks = []
    cue_tokens = [tok for tok in _paper_guide_cue_tokens(q) if tok not in {"equation", "formula", "variables"}]
    block_lookup, block_index_lookup = _paper_guide_block_lookup(blocks)
    # A subnumber or appendix label must be explicit in the current source.
    # Legacy integer-only indexes cannot prove which expression is meant.
    indexed_entry = {} if compound else _select_exact_equation_index_entry(
        load_paper_guide_equation_index(md_path),
        equation_number=equation_number,
        cue_tokens=cue_tokens,
    )
    indexed_image_only = str(indexed_entry.get("evidence_status") or "").strip().lower() == "image_only"

    best_index = -1
    best_block: dict = {}
    best_score = float("-inf")
    if indexed_entry:
        indexed_block_id = str(indexed_entry.get("block_id") or "").strip()
        indexed_anchor_id = str(indexed_entry.get("anchor_id") or "").strip()
        indexed_heading = str(indexed_entry.get("heading_path") or "").strip()
        indexed_markdown = str(indexed_entry.get("equation_markdown") or "").strip()
        if indexed_block_id and indexed_block_id in block_lookup:
            best_block = dict(block_lookup.get(indexed_block_id) or {})
            best_index = int(block_index_lookup.get(indexed_block_id, -1))
        elif indexed_markdown:
            best_block = {
                "kind": "equation",
                "block_id": indexed_block_id,
                "anchor_id": indexed_anchor_id,
                "heading_path": indexed_heading,
                "number": int(indexed_entry.get("equation_number") or equation_number),
                "raw_text": indexed_markdown,
                "text": normalize_inline_markdown(indexed_markdown),
            }
        if best_block:
            best_score = 32.0

    for idx, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        if indexed_image_only:
            # The source-backed conversion deliberately rejected editable math.
            # Do not let an adjacent number fragment override that decision.
            continue
        kind = str(block.get("kind") or "").strip().lower()
        raw_text = str(block.get("raw_text") or block.get("text") or "").strip()
        if not raw_text:
            continue
        try:
            block_equation_number = int(block.get("number") or 0)
        except Exception:
            block_equation_number = 0
        if block_equation_number <= 0:
            block_equation_number = int(extract_equation_number(raw_text) or 0)
        block_tag = str(block.get("equation_tag") or "").casefold()
        if compound:
            if kind != "equation" or block_tag != tag:
                continue
        elif block_equation_number != equation_number or (block_tag and block_tag != str(equation_number)):
            continue
        heading_low = str(block.get("heading_path") or "").strip().lower()
        text_low = raw_text.lower()
        score = 0.0
        if kind == "equation":
            score += 18.0
        if f"\\tag{{{tag or equation_number}}}" in raw_text:
            score += 8.0
        if any(token in heading_low for token in ("method", "background", "equation", "formula", "derivation")):
            score += 4.0
        if "$$" in raw_text:
            score += 2.0
        if cue_tokens:
            score += min(8.0, 2.0 * float(len([tok for tok in cue_tokens if tok in text_low or tok in heading_low])))
        if score > best_score:
            best_score = score
            best_index = idx
            best_block = block
    if best_index < 0 and not best_block and not indexed_image_only:
        return {}

    target_heading = str(
        best_block.get("heading_path") or indexed_entry.get("heading_path") or ""
    ).strip()

    def _same_heading(block: dict) -> bool:
        heading = str(block.get("heading_path") or "").strip()
        if target_heading:
            return heading == target_heading
        return not heading

    leadin_text = str(indexed_entry.get("context_before") or "").strip() if indexed_entry else ""
    leadin_block: dict = {}
    leadin_score = 4.0 if leadin_text else float("-inf")
    if best_index >= 0:
        for offset in range(1, 4):
            idx = best_index - offset
            if idx < 0:
                break
            block = blocks[idx]
            if not isinstance(block, dict):
                continue
            kind = str(block.get("kind") or "").strip().lower()
            if kind not in {"paragraph", "list_item", "blockquote"}:
                continue
            if not _same_heading(block):
                continue
            raw_text = str(block.get("raw_text") or block.get("text") or "").strip()
            if not raw_text:
                continue
            plain = normalize_inline_markdown(raw_text)
            low = plain.lower()
            score = 0.0
            if any(token in low for token in ("can be written as", "is defined as", "is given by", "can be expressed as")):
                score += 8.0
            if any(token in low for token in ("the color", "ray", "rendering", "volume")):
                score += 3.0
            if _looks_like_equation_explanation_block(raw_text):
                score -= 4.0
            score -= 0.1 * float(offset)
            if score > leadin_score:
                leadin_score = score
                leadin_text = raw_text
                leadin_block = block

    explanation_text = str(indexed_entry.get("context_after") or "").strip() if indexed_entry else ""
    explanation_block: dict = {}
    explanation_score = 5.0 if explanation_text else float("-inf")
    if best_index >= 0:
        for offset in range(1, 5):
            idx = best_index + offset
            if idx >= len(blocks):
                break
            block = blocks[idx]
            if not isinstance(block, dict):
                continue
            kind = str(block.get("kind") or "").strip().lower()
            if kind == "equation":
                break
            if kind not in {"paragraph", "list_item", "blockquote"}:
                continue
            if not _same_heading(block):
                break
            raw_text = str(block.get("raw_text") or block.get("text") or "").strip()
            if not raw_text:
                continue
            plain = normalize_inline_markdown(raw_text)
            low = plain.lower()
            score = 0.0
            if _looks_like_equation_explanation_block(raw_text):
                score += 10.0
            if low.startswith("where "):
                score += 8.0
            if any(token in low for token in ("denotes", "represents", "is defined as", "near and far bounds")):
                score += 4.0
            if cue_tokens:
                score += min(6.0, 1.5 * float(len([tok for tok in cue_tokens if tok in low])))
            score -= 0.1 * float(offset)
            if score > explanation_score:
                explanation_score = score
                explanation_text = raw_text
                explanation_block = block

    # The block's readable text is a location hint, never editable notation.
    block_image = best_block.get("conversion_fallback_kind") == "equation_image"
    image_only = indexed_image_only or block_image
    raw = str(best_block.get("raw_text") or best_block.get("text") or "").strip()
    equation_markdown = "" if image_only else raw
    if not equation_markdown and not image_only:
        return {}

    image_locate_anchor = str(indexed_entry.get("locate_anchor") or (raw if block_image else "")).strip()

    return {
        "source_path": src,
        "heading_path": target_heading,
        "equation_number": int(equation_number),
        "equation_tag": str(best_block.get("equation_tag") or equation_number),
        "equation_markdown": equation_markdown,
        "equation_block_id": str(best_block.get("block_id") or indexed_entry.get("block_id") or "").strip(),
        "equation_anchor_id": str(best_block.get("anchor_id") or indexed_entry.get("anchor_id") or "").strip(),
        "equation_anchor": normalize_inline_markdown(equation_markdown)[:900] or image_locate_anchor,
        "equation_evidence_status": "image_only" if image_only else "text",
        "equation_asset_name": str(indexed_entry.get("asset_name") or best_block.get("asset_name") or "").strip(),
        "leadin_text": str(leadin_text or "").strip(),
        "leadin_block_id": str((leadin_block or {}).get("block_id") or "").strip(),
        "leadin_anchor_id": str((leadin_block or {}).get("anchor_id") or "").strip(),
        "explanation_text": str(explanation_text or "").strip(),
        "explanation_block_id": str((explanation_block or {}).get("block_id") or "").strip(),
        "explanation_anchor_id": str((explanation_block or {}).get("anchor_id") or "").strip(),
    }


def _build_exact_equation_support_answer(record: dict) -> tuple[str, list[dict]]:
    rec = dict(record or {})
    equation_number = int(rec.get("equation_number") or 0)
    heading_path = str(rec.get("heading_path") or "").strip()
    equation_markdown = str(rec.get("equation_markdown") or "").strip()
    explanation_text = str(rec.get("explanation_text") or "").strip()
    leadin_text = str(rec.get("leadin_text") or "").strip()
    image_only = str(rec.get("equation_evidence_status") or "").strip().lower() == "image_only"

    lines: list[str] = []
    tag = str(rec.get("equation_tag") or equation_number)
    intro = f"Equation ({tag}) is stated"
    if heading_path:
        intro += f" in {heading_path}"
    else:
        intro += " in the paper"
    if image_only:
        intro += ". The verified conversion preserved it as a source image, so I won't reconstruct unverified editable notation."
    else:
        intro += ":"
    lines.append(intro)
    if leadin_text:
        lines.append(f"The lead-in sentence says: {leadin_text}")
    if equation_markdown:
        lines.append("")
        lines.append(equation_markdown)

    support_resolution: list[dict] = []
    if equation_markdown:
        support_resolution.append(
            {
                "source_path": str(rec.get("source_path") or "").strip(),
                "block_id": str(rec.get("equation_block_id") or "").strip(),
                "anchor_id": str(rec.get("equation_anchor_id") or "").strip(),
                "heading_path": heading_path,
                "locate_anchor": equation_markdown,
                "claim_type": "formula_claim",
                "cite_policy": "locate_only",
                "segment_text": equation_markdown,
                "segment_index": -1,
                "equation_number": int(equation_number or 0),
                "equation_tag": tag,
            }
        )
    elif image_only:
        locate_anchor = str(rec.get("equation_anchor") or "").strip()
        support_resolution.append(
            {
                "source_path": str(rec.get("source_path") or "").strip(),
                "block_id": str(rec.get("equation_block_id") or "").strip(),
                "anchor_id": str(rec.get("equation_anchor_id") or "").strip(),
                "heading_path": heading_path,
                "locate_anchor": locate_anchor,
                "claim_type": "formula_location_claim",
                "cite_policy": "locate_only",
                "segment_text": intro,
                "segment_index": -1,
                "equation_number": int(equation_number or 0),
                "equation_tag": tag,
                "asset_name": str(rec.get("equation_asset_name") or "").strip(),
            }
        )

    if explanation_text:
        explanation_line = f"The variable definitions appear immediately after the equation: {explanation_text}"
        lines.append("")
        lines.append(explanation_line)
        support_resolution.append(
            {
                "source_path": str(rec.get("source_path") or "").strip(),
                "block_id": str(rec.get("explanation_block_id") or "").strip(),
                "anchor_id": str(rec.get("explanation_anchor_id") or "").strip(),
                "heading_path": heading_path,
                "locate_anchor": explanation_line,
                "claim_type": "equation_explanation_claim",
                "cite_policy": "locate_only",
                "segment_text": explanation_line,
                "segment_index": -1,
                "equation_number": int(equation_number or 0),
            }
        )

    return "\n".join(lines).strip(), support_resolution


_PAPER_GUIDE_CITATION_EXACT_SUPPORT_RE = re.compile(
    r"(?i)("
    r"where\s+is\s+that\s+stated\s+exactly|where\s+exactly|exact\s+supporting\s+part|"
    r"exact\s+supporting\s+sentence(?:s)?|exact\s+supporting\s+sentence\(s\)|"
    r"exact\s+sentence(?:s)?|supporting\s+sentence(?:s)?|point\s+me\s+to|"
    r"\u5f15\u7528\u7f16\u53f7|\u53c2\u8003\u6587\u732e\u7f16\u53f7|\u6587\u5185\u5f15\u7528|\u6587\u5185\u53c2\u8003|"
    r"\u539f\u6587.*?(?:\u54ea\u91cc|\u54ea\u513f).*?(?:\u5199|\u8bf4|\u63d0\u5230)|"
    r"(?:\u54ea\u91cc|\u54ea\u513f).{0,6}\u660e\u786e.{0,10}(?:\u5199|\u8bf4|\u63d0\u5230)|"
    r"\u7ed9\u51fa.*?(?:\u539f\u6587|\u539f\u53e5).*?(?:\u652f\u6301|\u8bc1\u636e)|"
    r"\u53ef\u5b9a\u4f4d.*?(?:\u539f\u6587|\u652f\u6301|\u8bc1\u636e)"
    r")"
)


def _paper_guide_prompt_requests_exact_citation_support(prompt: str) -> bool:
    q = str(prompt or "").strip()
    if not q:
        return False
    if re.search(
        r"(?:参考文献|文献|引用)\s*(?:第\s*)?[\[(（【]?\s*\d{1,4}|"
        r"(?i:\b(?:reference|ref\.?|citation)\s*(?:entry\s*)?(?:no\.?\s*)?[\[(]?\s*\d{1,4})",
        q,
    ):
        return True
    return bool(_PAPER_GUIDE_CITATION_EXACT_SUPPORT_RE.search(q))


_PAPER_GUIDE_FIGURE_CAPTION_EXACT_SUPPORT_RE = re.compile(
    r"(?i)("
    r"exact\s+supporting\s+caption\s+clause|caption\s+clause|exact\s+caption|"
    r"\u56fe\u6ce8.*?(?:\u539f\u6587|\u539f\u53e5)|"
    r"(?:\u539f\u6587|\u539f\u53e5).*?\u56fe\u6ce8|"
    r"\u56fe\u6ce8.*?\u53e5"
    r")"
)


def _paper_guide_prompt_requests_exact_figure_caption_support(prompt: str) -> bool:
    q = str(prompt or "").strip()
    if not q:
        return False
    return bool(_PAPER_GUIDE_FIGURE_CAPTION_EXACT_SUPPORT_RE.search(q))


def _extract_caption_panel_clause(text: str, *, panel_letter: str) -> str:
    raw = str(text or "").strip()
    panel = str(panel_letter or "").strip().lower()
    if (not raw) or (not panel) or (panel < "a") or (panel > "z"):
        return ""
    # Extract the panel clause from a caption block. Support common styles:
    # - "(f) ...; (g) ..." (parenthesized)
    # - "**f** ..." (bold markdown)
    # - "f The ..." / "f ..." (plain, often after punctuation or at start)
    markers: list[tuple[int, str]] = []
    for m in re.finditer(r"\(\s*([A-Za-z])\s*\)", raw):
        markers.append((int(m.start()), str(m.group(1) or "").strip().lower()))
    for m in re.finditer(r"\*\*\s*([A-Za-z])\s*\*\*", raw):
        markers.append((int(m.start()), str(m.group(1) or "").strip().lower()))
    # Plain markers like "a The ..." at the start or after punctuation.
    for m in re.finditer(r"(?m)(?:^|[.;:])\s*([A-Ga-g])\s+(?=[A-Z])", raw):
        markers.append((int(m.start(1)), str(m.group(1) or "").strip().lower()))

    if not markers:
        return ""
    markers.sort(key=lambda it: (int(it[0]), str(it[1])))

    # Pick the first occurrence of the requested panel letter.
    start = -1
    for pos, letter in markers:
        if letter == panel:
            start = int(pos)
            break
    if start < 0:
        return ""
    end = -1
    for pos, _letter in markers:
        if int(pos) > start:
            end = int(pos)
            break

    clause = raw[start:end].strip() if end > 0 else raw[start:].strip()
    clause = re.sub(r"\s+", " ", clause).strip()
    return clause[:900]


def _extract_caption_clause_superscript_ref_nums(text: str, *, max_nums: int = 6) -> list[int]:
    """
    Extract numeric citation-like superscripts from a caption clause.

    Conservative heuristic: ignore a superscript if the preceding non-space character is a digit
    (to avoid treating 10^{15} as a reference).
    """
    src = str(text or "")
    if not src:
        return []
    try:
        limit = max(1, int(max_nums))
    except Exception:
        limit = 6
    out: list[int] = []
    seen: set[int] = set()
    for m in re.finditer(r"\^\{\s*([0-9][0-9,\s\-\u2013\u2014\u2212]*[0-9])\s*\}", src):
        caret_pos = int(m.start(0))
        prev = ""
        j = caret_pos - 1
        while j >= 0:
            ch = src[j]
            if ch.isspace():
                j -= 1
                continue
            prev = ch
            break
        if prev.isdigit():
            continue
        spec = str(m.group(1) or "").strip()
        if not spec:
            continue
        for n in parse_ref_num_set(spec, max_items=12):
            if n <= 0 or n in seen:
                continue
            seen.add(n)
            out.append(int(n))
            if len(out) >= limit:
                return out
    return out


def _resolve_exact_figure_panel_caption_support_from_source(
    source_path: str,
    *,
    prompt: str,
    db_dir: Path | None,
) -> dict:
    src = str(source_path or "").strip()
    q = str(prompt or "").strip()
    if (not src) or (not q):
        return {}
    panel_letters = _extract_prompt_panel_letters(q)
    if not panel_letters:
        return {}
    panel = str(panel_letters[0] or "").strip().lower()
    fig_num = int(_extract_figure_number(q) or 0)
    if fig_num <= 0:
        # If the prompt doesn't specify a figure number, don't guess.
        return {}

    md_path = _resolve_paper_guide_md_path(src, db_dir=db_dir)
    if not isinstance(md_path, Path) or (not md_path.exists()):
        return {}

    blocks = list(load_source_blocks(md_path) or [])
    figure_rows = load_paper_guide_figure_index(md_path)
    figure_scope = extract_figure_scope_from_text(q, default_main=True)
    indexed_figure = _select_exact_figure_index_entry(
        figure_rows,
        figure_number=fig_num,
        figure_scope=figure_scope,
    )
    if indexed_figure:
        figure_block_id = str(indexed_figure.get("figure_block_id") or "").strip()
        caption_block_id = str(indexed_figure.get("caption_block_id") or "").strip()
        caption_anchor_id = str(indexed_figure.get("caption_anchor_id") or "").strip()
        caption_blocks = _collect_linked_figure_caption_blocks(
            blocks,
            figure_block_id=figure_block_id,
            caption_block_id=caption_block_id,
        )
        caption_text_parts = [
            str(block.get("raw_text") or block.get("text") or "").strip()
            for block in caption_blocks
            if isinstance(block, dict) and str(block.get("raw_text") or block.get("text") or "").strip()
        ]
        indexed_caption = str(indexed_figure.get("locate_anchor") or indexed_figure.get("caption") or "").strip()
        if indexed_caption:
            caption_text_parts.append(indexed_caption)
        combined_caption = " ".join(part for part in caption_text_parts if part).strip()
        clause = _extract_caption_panel_clause(combined_caption, panel_letter=panel)
        if clause:
            heading = (
                str(indexed_figure.get("heading_path") or "").strip()
                or str((caption_blocks[0] if caption_blocks else {}).get("heading_path") or "").strip()
            )
            block_id = caption_block_id or figure_block_id
            anchor_id = caption_anchor_id or str(indexed_figure.get("anchor_id") or "").strip()
            if (not anchor_id) and caption_blocks:
                anchor_id = str(caption_blocks[0].get("anchor_id") or "").strip()
            return {
                "source_path": src,
                "block_id": block_id,
                "anchor_id": anchor_id,
                "heading_path": heading,
                "locate_anchor": clause,
                "claim_type": "figure_panel",
                "cite_policy": "locate_only",
                "segment_text": clause,
                "segment_index": -1,
                "figure_number": int(fig_num),
                "figure_scope": str(indexed_figure.get("figure_scope") or figure_scope).strip(),
                "figure_key": str(indexed_figure.get("figure_key") or f"{figure_scope}:{fig_num}").strip(),
                "panel_letters": [panel],
            }

    best: dict = {}
    best_score = float("-inf")
    fig_marker_re = re.compile(rf"(?i)\b(?:figure|fig)\.?\s*{int(fig_num)}\b")
    caption_start_re = re.compile(r"(?i)^\s*(?:\*\*)?\s*(?:figure|fig)\.?\s*(\d{1,4})\b")
    scope_left = 0
    scope_heading = ""
    for block in blocks:
        if not isinstance(block, dict):
            continue
        kind = str(block.get("kind") or "").strip().lower()
        if kind not in {"paragraph", "list_item", "blockquote"}:
            continue
        text = str(block.get("raw_text") or block.get("text") or "").strip()
        if not text:
            continue
        heading = str(block.get("heading_path") or "").strip()
        block_scope = normalize_figure_scope(block.get("figure_scope")) or extract_figure_scope_from_text(text)
        if block_scope and block_scope != figure_scope:
            continue

        # If we're entering another figure caption, close the current scope.
        m_other = caption_start_re.match(text)
        if m_other:
            try:
                other_num = int(m_other.group(1))
            except Exception:
                other_num = 0
            if other_num > 0 and other_num != int(fig_num):
                scope_left = 0
                scope_heading = ""

        # Caption blocks are often split, e.g.:
        # "Figure 6. ..." (one paragraph) then "a ... b ..." (next paragraph).
        # Track a short window after we see the "Figure N" marker in any block.
        if fig_marker_re.search(text):
            scope_left = max(scope_left, 4)
            scope_heading = heading

        in_scope = bool(fig_marker_re.search(text)) or bool(
            scope_left > 0 and (not scope_heading or heading == scope_heading)
        )
        if scope_left > 0:
            scope_left -= 1
        if not in_scope:
            continue

        clause = _extract_caption_panel_clause(text, panel_letter=panel)
        if not clause:
            continue
        # Score by matching prompt cue tokens in the clause (avoid paper-title bleed).
        q_tokens = [tok for tok in _paper_guide_cue_tokens(q) if tok not in {"figure", "panel", "caption"}]
        clause_low = clause.lower()
        shared = [tok for tok in q_tokens if tok and tok in clause_low]
        score = 10.0 + min(10.0, 2.0 * float(len(shared)))
        # Prefer shorter, more clause-like excerpts over whole-captions.
        score += max(0.0, 6.0 - (0.004 * float(len(clause))))
        if score > best_score:
            best_score = score
            best = {
                "source_path": src,
                "block_id": str(block.get("block_id") or "").strip(),
                "anchor_id": str(block.get("anchor_id") or "").strip(),
                "heading_path": heading,
                "locate_anchor": clause,
                "claim_type": "figure_panel",
                "cite_policy": "locate_only",
                "segment_text": clause,
                "segment_index": -1,
                "figure_number": int(fig_num),
                "figure_scope": figure_scope,
                "figure_key": f"{figure_scope}:{fig_num}",
                "panel_letters": [panel],
            }
    return best if best_score >= 8.0 else {}


def _resolve_exact_citation_lookup_support_from_source(
    source_path: str,
    *,
    prompt: str,
    db_dir: Path | None,
) -> dict:
    src = str(source_path or "").strip()
    q = str(prompt or "").strip()
    if (not src) or (not q):
        return {}
    md_path = _resolve_paper_guide_md_path(src, db_dir=db_dir)

    explicit_ref_num = 0
    for pattern in (
        r"(?:参考文献|文献|引用)\s*(?:第\s*)?[\[(（【]?\s*(\d{1,4})",
        r"(?i)\b(?:reference|ref\.?|citation)\s*(?:entry\s*)?(?:no\.?\s*)?[\[(]?\s*(\d{1,4})",
    ):
        match = re.search(pattern, q)
        if not match:
            continue
        try:
            explicit_ref_num = int(match.group(1))
        except Exception:
            explicit_ref_num = 0
        if explicit_ref_num > 0:
            break

    if explicit_ref_num > 0 and isinstance(md_path, Path) and md_path.exists():
        exact_reference = next(
            (
                dict(raw)
                for raw in list(load_paper_guide_reference_index(md_path) or [])
                if isinstance(raw, dict) and int(raw.get("ref_num") or 0) == explicit_ref_num
            ),
            {},
        )
        if exact_reference:
            reference_entry = str(exact_reference.get("text") or "").strip()
            reference_title = str(exact_reference.get("title") or "").strip()
            exact_block: dict = {}
            try:
                candidate_blocks = list(load_source_blocks(md_path) or [])
            except Exception:
                candidate_blocks = []
            block_matches: list[tuple[int, dict]] = []
            for block in candidate_blocks:
                if not isinstance(block, dict):
                    continue
                raw_text = str(block.get("raw_text") or block.get("text") or "").strip()
                if not raw_text:
                    continue
                if reference_title and reference_title.lower() not in raw_text.lower():
                    continue
                if (not reference_title) and reference_entry and reference_entry.lower() not in raw_text.lower():
                    continue
                kind = str(block.get("kind") or "").strip().lower()
                score = (0 if kind == "list_item" else 1) * 10000 + len(raw_text)
                block_matches.append((score, dict(block)))
            if block_matches:
                block_matches.sort(key=lambda item: item[0])
                exact_block = dict(block_matches[0][1])
            locate_anchor = str(
                exact_block.get("raw_text")
                or exact_block.get("text")
                or reference_entry
                or reference_title
            ).strip()
            return {
                "source_path": str(md_path),
                "block_id": str(exact_block.get("block_id") or "").strip(),
                "anchor_id": str(exact_block.get("anchor_id") or "").strip(),
                "heading_path": str(exact_block.get("heading_path") or "References").strip(),
                "locate_anchor": locate_anchor,
                "claim_type": "reference_entry",
                "cite_policy": "prefer_ref",
                "segment_text": locate_anchor,
                "segment_index": -1,
                "ref_nums": [explicit_ref_num],
                "candidate_refs": [explicit_ref_num],
                "resolved_ref_num": explicit_ref_num,
                "reference_title": reference_title,
                "reference_entry": reference_entry,
            }

    requested_title = ""
    quote_pattern = r"[\"\u201c\u201d\u300c\u300d\u300e\u300f]([^\"\u201c\u201d\u300c\u300d\u300e\u300f\n]{8,240})[\"\u201c\u201d\u300c\u300d\u300e\u300f]"
    for match in re.finditer(quote_pattern, q):
        candidate = str(match.group(1) or "").strip()
        if len(candidate.split()) >= 3 or len(candidate) >= 12:
            requested_title = candidate
            break

    if requested_title and isinstance(md_path, Path) and md_path.exists():
        requested_norm = normalize_inline_markdown(requested_title).strip().lower()
        requested_tokens = set(_paper_guide_cue_tokens(requested_title))
        best_reference: dict = {}
        best_title_score = 0.0
        for raw in list(load_paper_guide_reference_index(md_path) or []):
            if not isinstance(raw, dict):
                continue
            title = str(raw.get("title") or "").strip()
            if not title:
                continue
            title_norm = normalize_inline_markdown(title).strip().lower()
            title_tokens = set(_paper_guide_cue_tokens(title))
            if not title_norm:
                continue
            exact = requested_norm == title_norm or requested_norm in title_norm or title_norm in requested_norm
            overlap = len(requested_tokens.intersection(title_tokens))
            coverage = float(overlap) / float(max(1, len(requested_tokens)))
            precision = float(overlap) / float(max(1, len(title_tokens)))
            score = 1.0 if exact else (0.65 * coverage) + (0.35 * precision)
            if score > best_title_score:
                best_title_score = score
                best_reference = dict(raw)
        if (not best_reference) or best_title_score < 0.82:
            return {"not_found": True, "requested_title": requested_title, "source_path": src}

        ref_num = int(best_reference.get("ref_num") or 0)
        mentions = [
            dict(item)
            for item in list(best_reference.get("citation_mentions") or [])
            if isinstance(item, dict)
        ]
        best_mention: dict = {}
        best_mention_score = float("-inf")
        query_tokens = set(_paper_guide_citation_lookup_query_tokens(q))
        for mention in mentions:
            context = str(mention.get("citation_context") or "").strip(" .")
            if not context:
                continue
            context_tokens = set(_paper_guide_citation_lookup_query_tokens(context))
            score = float(len(query_tokens.intersection(context_tokens)))
            if re.search(r"(?i)compress(?:ed|ive)\s+sensing", requested_title) and re.search(
                r"(?i)compress(?:ed|ive)\s+sensing", context
            ):
                score += 4.0
            if score > best_mention_score:
                best_mention_score = score
                best_mention = mention
        context = str(best_mention.get("citation_context") or "").strip()
        context = re.sub(r"^\.{3}|\.{3}$", "", context).strip()
        if not context:
            context = str(best_reference.get("first_citation_context") or best_reference.get("text") or "").strip()
        return {
            "source_path": src,
            "block_id": str(best_mention.get("block_id") or "").strip(),
            "anchor_id": str(best_mention.get("anchor_id") or "").strip(),
            "heading_path": str(
                best_mention.get("heading_path") or best_reference.get("first_citation_location") or "References"
            ).strip(),
            "locate_anchor": context,
            "claim_type": "prior_work",
            "cite_policy": "prefer_ref",
            "segment_text": context,
            "segment_index": -1,
            "ref_nums": [ref_num],
            "candidate_refs": [ref_num],
            "resolved_ref_num": ref_num,
            "reference_title": str(best_reference.get("title") or requested_title).strip(),
            "reference_entry": str(best_reference.get("text") or "").strip(),
        }

    hits = _paper_guide_targeted_source_block_hits(
        bound_source_path=src,
        prompt=q,
        db_dir=db_dir,
        limit=10,
        citation_lookup_query_tokens=_paper_guide_citation_lookup_query_tokens,
        citation_lookup_signal_score=_paper_guide_citation_lookup_signal_score,
        resolve_support_slot_block=None,
    )
    explicit_ref_list_request = bool(
        re.search(r"(?i)\b(?:reference\s+list|works?\s+cited|bibliography)\b", q)
    )
    prefers_single_reference = bool(
        _paper_guide_prompt_prefers_single_reference(q)
        or _paper_guide_prompt_requests_naive_source_trace(q)
    )
    query_tokens = set(_paper_guide_citation_lookup_query_tokens(q))
    query_focus_tokens: set[str] = set()
    for tok in re.findall(r"\b[A-Za-z]+\d{2,}\b", q):
        query_focus_tokens.add(str(tok or "").strip().lower())
    for tok in re.findall(r"\b[A-Z]{3,}\b", q):
        query_focus_tokens.add(str(tok or "").strip().lower())
    if re.search(r"(?i)\bpascal\b", q):
        query_focus_tokens.add("pascal")
    if re.search(r"(?i)\bvoc\b", q):
        query_focus_tokens.add("voc")
    if not query_focus_tokens:
        # Generic citation questions without entity tokens (e.g. "higher-order spline")
        # still need stronger topical focus than broad "representation" clauses.
        for tok in query_tokens:
            if len(str(tok or "").strip()) >= 6 and str(tok).strip().lower() not in {"method", "section"}:
                query_focus_tokens.add(str(tok).strip().lower())
    focus_term = ""
    focus_match = re.search(r"(?i)\bcite(?:d|s)?\b[^\n]{0,80}\bfor\b\s+(?:the\s+)?([A-Za-z][A-Za-z0-9-]{1,36})", q)
    if focus_match:
        cand_focus = str(focus_match.group(1) or "").strip().lower()
        if cand_focus and cand_focus not in {"the", "a", "an", "this", "that", "it"}:
            focus_term = cand_focus
    focus_entity_tokens: set[str] = set(tok for tok in query_focus_tokens if any(ch.isdigit() for ch in tok))
    if "pascal" in query_focus_tokens:
        focus_entity_tokens.add("pascal")
    if "voc" in query_focus_tokens:
        focus_entity_tokens.add("voc")
    best_fragment = ""
    best_heading = ""
    best_refs: list[int] = []
    best_hit_meta: dict = {}
    best_score = float("-inf")
    seen_fragments: set[str] = set()
    scored_fragments: list[dict] = []
    blocks: list[dict] = []

    def _consider_fragment(*, heading: str, frag: str, meta: dict) -> None:
        nonlocal best_fragment, best_heading, best_refs, best_hit_meta, best_score
        refs = _extract_inline_reference_numbers(frag, max_candidates=6)
        if not refs:
            return
        frag_low = str(frag or "").strip().lower()
        focus_shared = [tok for tok in query_focus_tokens if tok in frag_low]
        entity_shared = [tok for tok in focus_entity_tokens if tok in frag_low]
        score = _paper_guide_citation_lookup_signal_score(
            prompt=q,
            heading=heading,
            text=frag,
            inline_refs=refs,
            explicit_ref_list_request=explicit_ref_list_request,
        )
        score += min(6.0, 2.0 * float(len(refs)))
        direct_target_refs = _extract_paper_guide_local_citation_lookup_refs(
            frag,
            prompt=q,
            max_candidates=4,
        )
        local_target_refs = direct_target_refs or _select_paper_guide_local_citation_lookup_refs(
            frag,
            prompt=q,
            max_candidates=4,
        )
        if direct_target_refs:
            score += 14.0
            refs = list(direct_target_refs)
        elif local_target_refs:
            # Atom-level inference is useful as a fallback, but it must not receive
            # the same confidence bonus as an entity immediately followed by [n].
            refs = list(local_target_refs)
        if prefers_single_reference:
            if len(refs) == 1:
                score += 6.0
            else:
                score -= min(24.0, 4.0 * float(len(refs) - 1))
        if query_tokens:
            shared = set(_paper_guide_cue_tokens(frag)).intersection(query_tokens)
            score += min(12.0, 2.4 * float(len(shared)))
        if focus_shared:
            score += min(16.0, 4.0 * float(len(focus_shared)))
        elif query_focus_tokens:
            score -= 4.0
        if entity_shared:
            score += min(24.0, 8.0 * float(len(entity_shared)))
        elif focus_entity_tokens:
            score -= 12.0
        scored_fragments.append(
            {
                "heading": str(heading or "").strip(),
                "frag": str(frag or "").strip(),
                "refs": list(refs),
                "meta": dict(meta or {}),
                "score": float(score),
                "entity_shared": set(entity_shared),
            }
        )
        if score > best_score:
            best_score = score
            best_fragment = frag
            best_heading = heading
            best_refs = refs
            best_hit_meta = dict(meta or {})

    for hit in hits:
        if not isinstance(hit, dict):
            continue
        meta = hit.get("meta", {}) or {}
        heading = str(meta.get("heading_path") or meta.get("top_heading") or "").strip()
        text = str(hit.get("text") or "").strip()
        if not text:
            continue
        for frag in _paper_guide_citation_lookup_fragments(text):
            frag_key = normalize_inline_markdown(str(frag or "")).strip().lower()
            if not frag_key or frag_key in seen_fragments:
                continue
            seen_fragments.add(frag_key)
            _consider_fragment(heading=heading, frag=frag, meta=meta)

    # Always include a direct source-block scan for exact citation support.
    # Retrieval-only candidates can miss split lines around captions/figures.
    if isinstance(md_path, Path) and md_path.exists():
        try:
            blocks = list(load_source_blocks(md_path) or [])
        except Exception:
            blocks = []
        for block in blocks:
            if not isinstance(block, dict):
                continue
            kind = str(block.get("kind") or "").strip().lower()
            if kind not in {"paragraph", "list_item", "blockquote"}:
                continue
            heading = str(block.get("heading_path") or "").strip()
            text = str(block.get("raw_text") or block.get("text") or "").strip()
            if not text:
                continue
            meta = {
                "block_id": str(block.get("block_id") or "").strip(),
                "anchor_id": str(block.get("anchor_id") or "").strip(),
                "heading_path": heading,
            }
            fragments = _paper_guide_citation_lookup_fragments(text)
            combined_fragments = list(fragments)
            max_window = min(3, len(fragments))
            for window in range(2, max_window + 1):
                for idx in range(len(fragments) - window + 1):
                    combo = " ".join(str(fragments[idx + off] or "").strip() for off in range(window)).strip()
                    if combo:
                        combined_fragments.append(combo)
            for frag in combined_fragments:
                frag_key = normalize_inline_markdown(str(frag or "")).strip().lower()
                if not frag_key or frag_key in seen_fragments:
                    continue
                seen_fragments.add(frag_key)
                _consider_fragment(heading=heading, frag=frag, meta=meta)

    # If the query contains focus entities (e.g. VOC2007 / VOC2012), merge top fragments
    # that each cover different focus entities so split-line attributions can be recovered.
    if focus_entity_tokens and scored_fragments:
        target_focus = 2 if len(focus_entity_tokens) >= 2 else 1
        ranked = sorted(
            [row for row in scored_fragments if set(row.get("entity_shared") or set())],
            key=lambda row: (
                len(set(row.get("entity_shared") or set())),
                float(row.get("score") or 0.0),
            ),
            reverse=True,
        )
        merged_focus: set[str] = set()
        merged_refs: list[int] = []
        merged_frags: list[str] = []
        merged_heading = ""
        merged_meta: dict = {}
        for row in ranked:
            row_focus = set(row.get("entity_shared") or set())
            if merged_refs and not (row_focus - merged_focus):
                continue
            merged_focus.update(row_focus)
            frag_text = str(row.get("frag") or "").strip()
            if frag_text:
                merged_frags.append(frag_text)
            local_refs = _select_paper_guide_local_citation_lookup_refs(frag_text, prompt=q, max_candidates=4)
            use_refs = [int(n) for n in (local_refs or list(row.get("refs") or [])) if int(n) > 0]
            for n in use_refs:
                if n not in merged_refs:
                    merged_refs.append(n)
            if (not merged_heading) and str(row.get("heading") or "").strip():
                merged_heading = str(row.get("heading") or "").strip()
            if (not merged_meta) and isinstance(row.get("meta"), dict):
                merged_meta = dict(row.get("meta") or {})
            if len(merged_focus) >= target_focus and len(merged_refs) >= target_focus:
                break
        if len(merged_focus) >= target_focus and len(merged_refs) >= target_focus:
            merged_anchor = " ".join(
                part
                for part in dict.fromkeys(
                    str(part or "").strip()
                    for part in merged_frags
                )
                if part
            ).strip()
            if merged_anchor:
                best_fragment = merged_anchor
                best_heading = merged_heading or best_heading
                best_refs = list(merged_refs[:4])
                if merged_meta:
                    best_hit_meta = dict(merged_meta)
                best_score = max(best_score, 24.0)

    if (not best_fragment) or (not best_refs) or best_score < 6.0:
        indexed_reference = _resolve_reference_index_support_from_source(
            md_path=md_path,
            blocks=blocks,
            prompt=q,
            heading="",
            prefers_single_reference=prefers_single_reference,
        )
        if not indexed_reference:
            return {}
        fallback_refs = [int(n) for n in list(indexed_reference.get("candidate_refs") or []) if int(n) > 0]
        if not fallback_refs:
            return {}
        return {
            "source_path": src,
            "block_id": str(indexed_reference.get("block_id") or "").strip(),
            "anchor_id": str(indexed_reference.get("anchor_id") or "").strip(),
            "heading_path": str(indexed_reference.get("heading_path") or "").strip(),
            "locate_anchor": str(indexed_reference.get("locate_anchor") or "").strip(),
            "claim_type": "prior_work",
            "cite_policy": "prefer_ref",
            "segment_text": str(indexed_reference.get("locate_anchor") or "").strip(),
            "segment_index": -1,
            "ref_nums": list(fallback_refs[:4]),
        }

    local_refs = _select_paper_guide_local_citation_lookup_refs(best_fragment, prompt=q, max_candidates=4)
    if local_refs and ((len(best_refs) <= 1) or (not focus_entity_tokens)):
        best_refs = local_refs
    best_refs = _select_primary_refs_for_prompt(
        fragment=best_fragment,
        prompt=q,
        refs=best_refs,
        max_keep=4,
    )
    fragment_before_focus = str(best_fragment or "").strip()
    focused_fragment = _focus_citation_fragment_for_refs(
        fragment_before_focus,
        target_refs=best_refs,
        prompt=q,
    )
    if focused_fragment:
        focused_low = str(focused_fragment or "").strip().lower()
        focused_query_overlap = set(_paper_guide_citation_lookup_query_tokens(focused_fragment)).intersection(query_tokens)
        focused_entity_overlap = [tok for tok in query_focus_tokens if tok in focused_low]
        # Keep focused clause only when it still carries the question intent.
        # Otherwise keep the original longer fragment to preserve missing focus terms.
        if focused_query_overlap or focused_entity_overlap or (not query_tokens):
            best_fragment = focused_fragment
        else:
            best_fragment = fragment_before_focus

    # Some papers phrase attributions as a long sentence starting with a subordinate clause
    # ("When ..., ... (METHOD) ^{[n]} ..."). Those "When ..." leads can be treated as rhetorical
    # and occasionally get dropped during provenance segment selection. Prefer a later clause
    # that still contains the method term + inline ref so locate can bind reliably.
    frag0 = str(best_fragment or "").strip()
    low0 = frag0.lower()
    if low0.startswith(("when ", "while ", "if ")):
        ref_pos = frag0.find("$^{[")
        if ref_pos < 0:
            ref_pos = frag0.find("^{[")
        search_end = ref_pos if ref_pos > 0 else min(len(frag0), 320)
        comma = frag0.rfind(",", 0, search_end)
        if comma > 0:
            cand = frag0[comma + 1 :].strip()
            if len(cand) >= 40 and _extract_inline_reference_numbers(cand, max_candidates=6):
                # Keep this trim only when the candidate still carries prompt-focus cue tokens.
                # Otherwise it can drop the method term itself (for example ADMM) and hurt locate.
                cand_low = cand.lower()
                if focus_term and (focus_term not in cand_low):
                    cand = ""
                if not cand:
                    pass
                cand_tokens = set(_paper_guide_cue_tokens(cand))
                if cand and ((not query_tokens) or cand_tokens.intersection(query_tokens)):
                    best_fragment = cand

    return {
        "source_path": src,
        "block_id": str(best_hit_meta.get("block_id") or "").strip(),
        "anchor_id": str(best_hit_meta.get("anchor_id") or "").strip(),
        "heading_path": str(best_heading or best_hit_meta.get("heading_path") or "").strip(),
        "locate_anchor": str(best_fragment or "").strip(),
        "claim_type": "prior_work",
        "cite_policy": "prefer_ref",
        "segment_text": str(best_fragment or "").strip(),
        "segment_index": -1,
        "ref_nums": list(best_refs[:4]),
    }


def _force_exact_method_support_surface(
    answer: str,
    *,
    prompt: str,
    source_path: str,
    db_dir: Path | None,
    support_resolution: list[dict],
    support_slots: list[dict],
) -> str:
    text = str(answer or "").strip()
    if not _paper_guide_prompt_requests_exact_method_support(prompt):
        return text
    best = None
    for rec in list(support_resolution or []):
        if not isinstance(rec, dict):
            continue
        if str(rec.get("locate_anchor") or "").strip():
            best = rec
            break
    if best is None:
        for slot in list(support_slots or []):
            if not isinstance(slot, dict):
                continue
            if str(slot.get("locate_anchor") or "").strip():
                best = slot
                break
    locate_anchor = ""
    heading_path = ""
    if isinstance(best, dict):
        locate_anchor = str(best.get("locate_anchor") or "").strip()
        heading_path = str(best.get("heading_path") or best.get("heading") or "").strip()
    if not locate_anchor:
        focus_terms = _extract_paper_guide_method_focus_terms(prompt)
        excerpt = _extract_bound_paper_method_focus(
            source_path,
            db_dir=db_dir,
            focus_terms=focus_terms,
        )
        excerpt = _extract_paper_guide_method_detail_excerpt(
            excerpt,
            focus_terms=focus_terms,
        )
        locate_anchor = str(excerpt or "").strip()
        heading_path = heading_path or "retrieved method evidence"
    # For "exact supporting part" method prompts, the best UX is to surface the exact sentence from source blocks
    # even if the initial retrieved slot was off-target (common when BM25 hits are dominated by the title/intro).
    exact_record = _resolve_exact_method_support_from_source(
        source_path,
        prompt=prompt,
        db_dir=db_dir,
    )
    if exact_record:
        exact_anchor = str(exact_record.get("locate_anchor") or "").strip()
        exact_heading = str(exact_record.get("heading_path") or "").strip()
        if exact_anchor:
            locate_anchor = exact_anchor
            heading_path = exact_heading or heading_path or "retrieved method evidence"
    if not locate_anchor:
        return text
    if locate_anchor.lower() in text.lower():
        return text
    prefer_zh = bool(re.search(r"[\u4e00-\u9fff]", str(prompt or "")))
    if heading_path:
        if prefer_zh:
            return f"原文位置：{heading_path}。\n> {locate_anchor}"
        return f"Source location: {heading_path}.\n> {locate_anchor}"
    if prefer_zh:
        return f"原文位置：当前绑定论文的匹配段落。\n> {locate_anchor}"
    return f"Source location: matched passage in the bound paper.\n> {locate_anchor}"


def _apply_paper_guide_answer_postprocess(
    answer: str,
    *,
    paper_guide_mode: bool,
    prompt: str,
    prompt_for_user: str,
    prompt_family: str,
    special_focus_block: str,
    focus_source_path: str,
    direct_source_path: str,
    bound_source_path: str,
    db_dir: Path | None,
    answer_hits: list[dict],
    support_slots: list[dict],
    cards: list[dict],
    locked_citation_source: dict | None,
) -> tuple[str, list[dict]]:
    text = str(answer or "").strip()
    if not paper_guide_mode:
        return text, []

    support_resolution: list[dict] = []
    source_path = str(focus_source_path or direct_source_path or bound_source_path or "").strip()
    family = str(prompt_family or "").strip().lower()
    prompt_text = str(prompt_for_user or prompt or "").strip()

    if _paper_guide_prompt_requests_doc_map(prompt_text):
        doc_source_path = str(bound_source_path or source_path or "").strip()
        focused_path = _paper_guide_prompt_requests_focused_reading_path(prompt_text)
        recs = _resolve_doc_map_records_from_source(
            doc_source_path,
            prompt=prompt_text,
            db_dir=db_dir,
            max_items=24 if focused_path else 16,
        )
        if recs:
            if focused_path:
                recs = _select_focused_doc_map_records(recs, prompt=prompt_text, max_items=6)
            prefer_zh = bool(re.search(r"[\u4e00-\u9fff]", prompt_text))
            lines: list[str] = []
            lines.append(
                "可以先按这几处读：" if (prefer_zh and focused_path)
                else "可以按这些原文位置读：" if prefer_zh
                else "Start with these source anchors:" if focused_path
                else "Use these source anchors as a reading map:"
            )
            lines.append("")
            for i, rec in enumerate(recs, start=1):
                heading_path = str(rec.get("heading_path") or "").strip() or ("未命名小节" if prefer_zh else "Unheaded section")
                anchor = str(rec.get("locate_anchor") or "").strip()
                if not anchor:
                    continue
                lines.append(f"{int(i)}. {heading_path}")
                lines.append(f"> {anchor}")
                lines.append("")
            out = "\n".join(lines).rstrip()
            out = _sanitize_paper_guide_answer_for_user(
                out,
                has_hits=bool(answer_hits),
                prompt=prompt_text,
                prompt_family=family or "overview",
            )
            return out, list(recs)

    resolved_intent = _resolve_paper_guide_intent(
        prompt_text,
        prompt_family=family,
        answer_hits=list(answer_hits or []),
    )
    effective_family = str(resolved_intent.family or family or "").strip().lower()
    exact_source_path = str(bound_source_path or source_path or "").strip()
    exact_skill_result = _dispatch_paper_guide_exact_support_skill(
        prompt_text=prompt_text,
        resolved_intent=resolved_intent,
        source_path=exact_source_path,
        db_dir=db_dir,
        has_hits=bool(answer_hits),
        deps=PaperGuideExactSkillDeps(
            resolve_exact_method_support=_resolve_exact_method_support_from_source,
            resolve_exact_equation_support=_resolve_exact_equation_support_from_source,
            build_exact_equation_answer=_build_exact_equation_support_answer,
            resolve_exact_citation_lookup_support=_resolve_exact_citation_lookup_support_from_source,
            extract_inline_reference_numbers=_extract_inline_reference_numbers,
            resolve_exact_figure_panel_caption_support=_resolve_exact_figure_panel_caption_support_from_source,
            extract_caption_clause_superscript_ref_nums=_extract_caption_clause_superscript_ref_nums,
            sanitize_answer=_sanitize_paper_guide_answer_for_user,
        ),
    )
    if exact_skill_result is not None:
        return (
            str(exact_skill_result.answer_text or "").strip(),
            list(exact_skill_result.support_resolution or []),
        )

    if special_focus_block:
        text = _repair_paper_guide_focus_answer_generic(
            text,
            prompt=prompt_text,
            prompt_family=effective_family,
            special_focus_block=special_focus_block,
            source_path=source_path,
            db_dir=db_dir,
        )
    elif effective_family == "figure_walkthrough":
        figure_num = int(resolved_intent.target_figure or 0) or int(_requested_figure_number(prompt_text, answer_hits) or 0)
        if figure_num > 0:
            figure_scope = extract_figure_scope_from_text(prompt_text, default_main=True)
            figure_caption = _extract_bound_paper_figure_caption(
                source_path,
                figure_num=figure_num,
                db_dir=db_dir,
                figure_scope=figure_scope,
            )
            if figure_caption:
                text = _repair_paper_guide_focus_answer_generic(
                    text,
                    prompt=prompt_text,
                    prompt_family=effective_family,
                    special_focus_block=f"Paper-guide figure focus:\n- Caption excerpt:\n{figure_caption}",
                    source_path=source_path,
                    db_dir=db_dir,
                )

    text = _repair_reconstruction_method_taxonomy_answer(
        text,
        prompt=prompt_text,
        prompt_family=effective_family,
    )
    text = _soften_baseline_reproduction_inference(
        text,
        prompt=prompt_text,
    )
    refocus_source_parts: list[str] = []
    if source_path and re.search(
        r"\b(?:refocus|refocusing|out[ -]of[ -]focus)\b|重聚焦|重新对焦|离焦.{0,8}对焦",
        prompt_text,
        flags=re.I,
    ):
        md_path = _resolve_paper_guide_md_path(source_path, db_dir=db_dir)
        if md_path is not None:
            try:
                refocus_source_parts = [
                    str((block or {}).get("text") or (block or {}).get("raw_text") or "")
                    for block in load_source_blocks(md_path)
                    if isinstance(block, dict)
                    and re.search(
                        r"\bray[ -]tracing\b|\bwave propagation\b|\btwo steps?\b",
                        str((block or {}).get("text") or (block or {}).get("raw_text") or ""),
                        flags=re.I,
                    )
                ]
            except Exception:
                refocus_source_parts = []
    text = _ensure_refocus_mechanism_terms(
        text,
        prompt=prompt_text,
        evidence_parts=[
            special_focus_block,
            *[str((hit or {}).get("text") or "") for hit in list(answer_hits or []) if isinstance(hit, dict)],
            *[str((slot or {}).get("evidence_quote") or "") for slot in list(support_slots or []) if isinstance(slot, dict)],
            *[str((card or {}).get("snippet") or (card or {}).get("evidence_quote") or "") for card in list(cards or []) if isinstance(card, dict)],
            *refocus_source_parts,
        ],
    )
    text, support_resolution = _ground_paper_guide_answer_support(
        text,
        support_slots=support_slots,
        prompt_family=effective_family,
        db_dir=db_dir,
    )
    if effective_family in {"overview", "method"} and _paper_guide_prompt_requests_component_role_explanation(prompt_text):
        support_resolution = _merge_support_resolution_by_segment_text(
            support_resolution,
            _resolve_component_role_support_from_source(
                exact_source_path,
                prompt=prompt_text,
                answer_text=text,
                db_dir=db_dir,
            ),
        )
    if effective_family == "citation_lookup":
        normalized_support: list[dict] = []
        for rec in list(support_resolution or []):
            if not isinstance(rec, dict):
                continue
            rec_out = dict(rec)
            claim_type = str(rec_out.get("claim_type") or "").strip().lower()
            cite_policy = str(rec_out.get("cite_policy") or "").strip().lower()
            may_resolve_upstream_ref = bool(
                cite_policy == "prefer_ref"
                or claim_type in {"prior_work", "borrowed_tool", "origin", "upstream_reference"}
            )
            if not may_resolve_upstream_ref:
                rec_out.pop("resolved_ref_num", None)
                rec_out.pop("candidate_refs", None)
                rec_out.pop("support_ref_candidates", None)
                normalized_support.append(rec_out)
                continue
            try:
                resolved_ref_num = int(rec_out.get("resolved_ref_num") or 0)
            except Exception:
                resolved_ref_num = 0
            if resolved_ref_num <= 0:
                candidate_refs: list[int] = []
                for item in list(rec_out.get("candidate_refs") or []):
                    try:
                        n = int(item)
                    except Exception:
                        continue
                    if n > 0 and n not in candidate_refs:
                        candidate_refs.append(n)
                for item in list(rec_out.get("support_ref_candidates") or []):
                    try:
                        n = int(item)
                    except Exception:
                        continue
                    if n > 0 and n not in candidate_refs:
                        candidate_refs.append(n)
                if not candidate_refs:
                    locate_anchor = str(rec_out.get("locate_anchor") or rec_out.get("segment_text") or "").strip()
                    if locate_anchor:
                        candidate_refs = _select_paper_guide_local_citation_lookup_refs(
                            locate_anchor,
                            prompt=prompt_text,
                            max_candidates=4,
                        )
                    if not candidate_refs and locate_anchor:
                        candidate_refs = _extract_inline_reference_numbers(locate_anchor, max_candidates=4)
                if candidate_refs:
                    rec_out["candidate_refs"] = [int(n) for n in candidate_refs if int(n) > 0][:6]
                    rec_out["resolved_ref_num"] = int(rec_out["candidate_refs"][0])
            normalized_support.append(rec_out)
        support_resolution = normalized_support
    text = _inject_paper_guide_focus_citations(
        text,
        special_focus_block=special_focus_block,
        source_path=source_path,
        prompt_family=effective_family,
        prompt=prompt_text,
        db_dir=db_dir,
    )
    text = _inject_paper_guide_card_citations(
        text,
        cards=cards,
        prompt_family=effective_family,
    )
    if effective_family in _PAPER_GUIDE_LOCATE_ONLY_DROP_FAMILIES:
        text = _drop_paper_guide_locate_only_line_citations(
            text,
            support_resolution=support_resolution,
        )
    if locked_citation_source and effective_family == "method":
        text = _promote_paper_guide_numeric_reference_citations(
            text,
            locked_source=locked_citation_source,
        )
    if effective_family in {"method", "reproduce"}:
        # For exact-method-support questions, always resolve against the bound paper path if available.
        # (focus_source_path can be a PDF name/path in some flows and may not map back to the md reliably.)
        method_source_path = str(bound_source_path or source_path or "").strip()
        exact_source_support = (
            _resolve_exact_method_support_from_source(
                method_source_path,
                prompt=prompt_text,
                db_dir=db_dir,
            )
            if _paper_guide_prompt_requests_exact_method_support(prompt_text)
            else {}
        )
        text = _force_exact_method_support_surface(
            text,
            prompt=prompt_text,
            source_path=method_source_path,
            db_dir=db_dir,
            support_resolution=support_resolution,
            support_slots=support_slots,
        )
        text = _strip_method_focus_contradictions(
            text,
            prompt=prompt_text,
        )
        if exact_source_support and not any(
            str(rec.get("locate_anchor") or "").strip()
            for rec in list(support_resolution or [])
            if isinstance(rec, dict)
        ):
            rec_out = dict(exact_source_support)
            # This record is synthesized post-answer and should be matched to the quote segment by surface,
             # not by a default segment index (0), which would bind it to the wrong segment.
            rec_out.setdefault("segment_index", -1)
            support_resolution.append(rec_out)
    elif effective_family == "box_only":
        text = _surface_plain_text_box_formula(
            text,
            support_resolution=support_resolution,
        )
    text = _sanitize_paper_guide_answer_for_user(
        text,
        has_hits=bool(answer_hits),
        prompt=prompt_text,
        prompt_family=effective_family,
    )
    return text, support_resolution
