from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

from kb.chat_store import ChatStore
from kb.research_answer_plan import infer_research_question_facets


_RESEARCH_BASKET_SYNTHETIC_SOURCE_PREFIX = "__research_basket__/"

_RESEARCH_FACET_HIT_PATTERNS: dict[str, re.Pattern[str]] = {
    "problem": re.compile(
        r"(?i)\b(?:introduction|background|motivation|problem|challenge|objective)\b|研究问题|研究动机|背景|挑战|目标"
    ),
    "method": re.compile(
        r"(?i)\b(?:methods?|approach|architecture|algorithm|workflow|implementation|network|model)\b|方法|原理|算法|架构|实现|模型"
    ),
    "results": re.compile(
        r"(?i)\b(?:results?|experiments?|evaluation|performance|table|fig(?:ure)?|psnr|ssim|accuracy|auc|f1|metric|outperform)\b|\b\d+(?:\.\d+)?\s*(?:db|%)\b|结果|实验|评估|性能|表\s*\d+|图\s*\d+|指标"
    ),
    "limitations": re.compile(
        r"(?i)\b(?:limitations?|discussion|assumptions?|failure|future\s+work|scope)\b|局限|不足|讨论|假设|失败|未来工作|适用边界"
    ),
}


def _research_hit_facets(hit: dict | None) -> set[str]:
    item = dict(hit or {})
    meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
    haystack = "\n".join(
        (
            str(meta.get("heading_path") or ""),
            str(meta.get("block_kind") or meta.get("kind") or ""),
            str(item.get("text") or ""),
        )
    )
    return {
        facet
        for facet, pattern in _RESEARCH_FACET_HIT_PATTERNS.items()
        if pattern.search(haystack)
    }


def _balance_research_facet_hits(
    *,
    selected_hits: list[dict] | None,
    candidate_hits: list[dict] | None,
    requested_facets: list[str] | None,
    limit: int,
) -> list[dict]:
    facets = [
        facet
        for facet in list(requested_facets or [])
        if facet in _RESEARCH_FACET_HIT_PATTERNS
    ]
    if len(facets) < 2:
        return [dict(hit) for hit in list(selected_hits or []) if isinstance(hit, dict)]
    candidates = [
        dict(hit)
        for hit in [*list(selected_hits or []), *list(candidate_hits or [])]
        if isinstance(hit, dict)
    ]
    out: list[dict] = []
    seen: set[str] = set()

    def identity(hit: dict) -> str:
        meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
        return hashlib.sha1(
            (
                str(meta.get("source_path") or "")
                + "\n"
                + str(meta.get("block_id") or meta.get("heading_path") or "")
                + "\n"
                + str(hit.get("text") or "")
            ).encode("utf-8", "ignore")
        ).hexdigest()[:20]

    for facet in facets:
        matches = [hit for hit in candidates if facet in _research_hit_facets(hit)]
        matches.sort(
            key=lambda hit: (
                1
                if facet
                in _research_hit_facets(
                    {
                        "text": "",
                        "meta": {
                            "heading_path": str(
                                (hit.get("meta") or {}).get("heading_path") or ""
                            )
                        },
                    }
                )
                else 0,
                float(hit.get("score") or 0.0),
            ),
            reverse=True,
        )
        for hit in matches:
            key = identity(hit)
            if key in seen:
                continue
            seen.add(key)
            out.append(hit)
            break
    for hit in candidates:
        key = identity(hit)
        if key in seen:
            continue
        seen.add(key)
        out.append(hit)
    return out[: max(len(facets), max(1, int(limit or 1)))]


def _apply_research_facet_quality(
    finalize_state: dict,
    *,
    prompt: str,
) -> dict:
    state = dict(finalize_state or {})
    requested = infer_research_question_facets(prompt)
    if len(requested) < 2:
        return state
    answer = str(state.get("answer") or "")
    covered = infer_research_question_facets(answer)
    missing = [facet for facet in requested if facet not in covered]
    quality = (
        dict(state.get("answer_quality") or {})
        if isinstance(state.get("answer_quality"), dict)
        else {}
    )
    quality["requested_facets"] = requested
    quality["covered_facets"] = [facet for facet in requested if facet in covered]
    quality["missing_facets"] = missing
    quality["facet_coverage"] = round(
        (len(requested) - len(missing)) / max(1, len(requested)), 3
    )
    if missing:
        quality["minimum_ok"] = False
    state["answer_quality"] = quality
    return state


def _is_synthetic_research_basket_hit(hit: dict) -> bool:
    if not isinstance(hit, dict):
        return False
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    source_path = str((meta or {}).get("source_path") or "").strip()
    return bool(
        (meta or {}).get("research_basket_evidence")
        and (
            str((meta or {}).get("basket_source_role") or "").strip() == "synthetic_basket_item"
            or source_path.startswith(_RESEARCH_BASKET_SYNTHETIC_SOURCE_PREFIX)
        )
    )


def _compact_basket_refs_text(value: object, *, limit: int = 360) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) > limit:
        text = text[: max(1, limit - 1)].rstrip() + "..."
    return text


def _build_synthetic_research_basket_refs_hit(hit: dict) -> dict:
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    source_name = str((meta or {}).get("source_name") or "").strip()
    title = str((meta or {}).get("title") or "").strip()
    doi = str((meta or {}).get("doi") or "").strip()
    year = str((meta or {}).get("year") or "").strip()
    heading = str((meta or {}).get("heading_path") or "").strip()
    display_name = source_name or (f"Research basket: {title}" if title else "Research basket item")
    text = str(hit.get("text") or "").strip()
    summary = _compact_basket_refs_text(
        text
        or "Selected research-basket metadata is available for this answer.",
        limit=420,
    )
    why_bits = ["The user selected this item in the research basket for the current turn."]
    if doi:
        why_bits.append(f"DOI: {doi}.")
    if year:
        why_bits.append(f"Year: {year}.")
    why = _compact_basket_refs_text(" ".join(why_bits), limit=360)
    meta_out = dict(meta or {})
    meta_out["ref_pack_state"] = "ready"
    meta_out["ref_display_reason"] = str(meta_out.get("ref_display_reason") or "research_basket_evidence")
    meta_out["source_kind"] = "research_basket"
    ui_meta = {
        "display_name": display_name,
        "heading_path": heading,
        "score": 9.2,
        "score_pending": False,
        "score_tier": "high",
        "summary_line": summary,
        "summary_kind": "research_basket",
        "summary_label": "Research basket",
        "summary_title": "Selected Context",
        "summary_generation": "research_basket_context",
        "summary_basis": "User-selected research basket item for this answer",
        "why_line": why,
        "why_generation": "research_basket_context",
        "why_basis": "This card is retained because it was selected by the user, not because it resolves to a local PDF.",
        "semantic_badges": [{"text": "Research basket", "score": 1.0}],
        "can_open": False,
        "citation_meta": {
            "title": title,
            "doi": doi,
            "year": year,
            "source_name": display_name,
            "source_path": "",
        },
        "source_kind": "research_basket",
        "source_path": "",
        "reader_open": {},
    }
    ui_meta = {key: value for key, value in ui_meta.items() if value not in (None, "", [], {})}
    return {
        "text": summary,
        "score": float(hit.get("score") or 0.0) or 9.2,
        "meta": meta_out,
        "ui_meta": ui_meta,
    }


def _append_synthetic_research_basket_refs_hits(payload: dict | None, basket_hits: list[dict]) -> dict | None:
    if not basket_hits:
        return payload
    payload_out = dict(payload or {})
    hits = [dict(item) for item in list(payload_out.get("hits") or []) if isinstance(item, dict)]
    seen = {
        str(((item.get("meta") if isinstance(item.get("meta"), dict) else {}) or {}).get("source_path") or "").strip()
        for item in hits
    }
    added = 0
    for raw_hit in basket_hits:
        if not isinstance(raw_hit, dict):
            continue
        meta = raw_hit.get("meta") if isinstance(raw_hit.get("meta"), dict) else {}
        source_path = str((meta or {}).get("source_path") or "").strip()
        if source_path and source_path in seen:
            continue
        hits.append(_build_synthetic_research_basket_refs_hit(raw_hit))
        if source_path:
            seen.add(source_path)
        added += 1
    if added <= 0:
        return payload_out
    payload_out["hits"] = hits
    payload_out["payload_mode"] = str(payload_out.get("payload_mode") or "full").strip() or "full"
    payload_out["display_state"] = "ready"
    payload_out.pop("suppression_reason", None)
    payload_out.pop("suggestion", None)
    debug = dict(payload_out.get("pipeline_debug") or {}) if isinstance(payload_out.get("pipeline_debug"), dict) else {}
    debug["research_basket_synthetic_hit_count"] = int(added)
    debug["final_hit_count"] = int(len(hits))
    payload_out["pipeline_debug"] = debug
    return payload_out


def _build_precomputed_refs_render_payload(
    *,
    user_msg_id: int,
    prompt: str,
    answer: str = "",
    prompt_sig: str,
    hits: list[dict],
    scores: list[float],
    used_query: str,
    used_translation: bool,
    guide_mode: bool,
    guide_source_path: str,
    guide_source_name: str,
    library_db_path: Path | str | None,
    allow_expensive_llm: bool = False,
    primary_evidence: dict | None = None,
) -> tuple[dict | None, str]:
    mid = int(user_msg_id or 0)
    if mid <= 0:
        return None, ""
    docs = [dict(hit) for hit in list(hits or []) if isinstance(hit, dict)]
    if not docs:
        return None, ""
    docs_with_scores: list[tuple[dict, float]] = []
    for idx, doc in enumerate(docs):
        try:
            score = float(list(scores or [])[idx])
        except Exception:
            try:
                score = float(doc.get("score") or 0.0)
            except Exception:
                score = 0.0
        docs_with_scores.append((doc, score))
    synthetic_basket_docs = [doc for doc, _score in docs_with_scores if _is_synthetic_research_basket_hit(doc)]
    render_docs_with_scores = [
        (doc, score)
        for doc, score in docs_with_scores
        if not _is_synthetic_research_basket_hit(doc)
    ]
    for hit in docs:
        meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
        if str((meta or {}).get("ref_pack_state") or "").strip().lower() == "pending":
            return None, ""
    pack = {
        "user_msg_id": mid,
        "prompt": str(prompt or "").strip(),
        "answer": str(answer or "").strip(),
        "prompt_sig": str(prompt_sig or "").strip(),
        "hits": docs,
        "scores": list(scores or []),
        "used_query": str(used_query or "").strip(),
        "used_translation": bool(used_translation),
    }
    if isinstance(primary_evidence, dict) and primary_evidence:
        pack["primary_evidence"] = dict(primary_evidence)
    try:
        from api.reference_ui import enrich_refs_payload
        from api.routers.library import _md_dir, _pdf_dir
        from api.routers.references import _refs_pack_render_signature
        from kb.library_store import LibraryStore
    except Exception:
        return None, ""
    try:
        pdf_root = _pdf_dir()
    except Exception:
        pdf_root = None
    try:
        md_root = _md_dir()
    except Exception:
        md_root = None
    try:
        lib_store = LibraryStore(library_db_path) if library_db_path else None
    except Exception:
        lib_store = None
    try:
        if render_docs_with_scores:
            render_pack = dict(pack)
            render_pack["hits"] = [doc for doc, _score in render_docs_with_scores]
            render_pack["scores"] = [score for _doc, score in render_docs_with_scores]
            payload_by_user = enrich_refs_payload(
                {mid: render_pack},
                pdf_root=pdf_root,
                md_root=md_root,
                lib_store=lib_store,
                guide_mode=guide_mode,
                guide_source_path=str(guide_source_path or "").strip(),
                guide_source_name=str(guide_source_name or "").strip(),
                render_variant="bounded_full",
                allow_expensive_llm_for_ready=bool(allow_expensive_llm),
                allow_exact_locate=False,
            )
            payload = payload_by_user.get(mid) if isinstance(payload_by_user, dict) else None
        else:
            payload = {
                "user_msg_id": mid,
                "prompt": str(prompt or "").strip(),
                "answer": str(answer or "").strip(),
                "prompt_sig": str(prompt_sig or "").strip(),
                "hits": [],
                "scores": [],
                "used_query": str(used_query or "").strip(),
                "used_translation": bool(used_translation),
                "payload_mode": "full",
                "display_state": "ready",
                "pipeline_debug": {
                    "raw_hit_count": int(len(docs)),
                    "post_score_gate_hit_count": 0,
                    "post_focus_filter_hit_count": 0,
                    "post_llm_filter_hit_count": 0,
                },
            }
    except Exception:
        return None, ""
    payload = _append_synthetic_research_basket_refs_hits(payload, synthetic_basket_docs)
    if not isinstance(payload, dict) or (not payload):
        return None, ""
    try:
        sig = _refs_pack_render_signature(
            user_msg_id=mid,
            pack=pack,
            guide_mode=guide_mode,
            guide_source_path=str(guide_source_path or "").strip(),
            guide_source_name=str(guide_source_name or "").strip(),
        )
    except Exception:
        sig = ""
    return payload, str(sig or "").strip()


def _extract_doc_list_contract(paper_guide_contracts: dict | None) -> list[dict]:
    contracts = dict(paper_guide_contracts or {})
    rows = [dict(item) for item in list(contracts.get("doc_list") or []) if isinstance(item, dict)]
    return rows


def _load_stored_doc_list_contract(
    *,
    chat_db: Path | str,
    conv_id: str,
    assistant_msg_id: int,
) -> list[dict]:
    amid = int(assistant_msg_id or 0)
    if amid <= 0:
        return []
    try:
        chat_store = ChatStore(Path(str(chat_db or "")).expanduser())
        messages = chat_store.get_messages(str(conv_id or "").strip())
    except Exception:
        return []
    for rec in list(messages or []):
        try:
            mid = int(rec.get("id") or 0)
        except Exception:
            mid = 0
        if mid != amid:
            continue
        meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
        contracts = meta.get("paper_guide_contracts") if isinstance(meta.get("paper_guide_contracts"), dict) else {}
        return _extract_doc_list_contract(contracts)
    return []


def _await_stored_doc_list_contract(
    *,
    chat_db: Path | str,
    conv_id: str,
    assistant_msg_id: int,
    wait_timeout_s: float = 0.0,
    poll_interval_s: float = 0.1,
) -> list[dict]:
    timeout_s = max(0.0, float(wait_timeout_s or 0.0))
    deadline = time.time() + timeout_s
    while True:
        rows = _load_stored_doc_list_contract(
            chat_db=chat_db,
            conv_id=conv_id,
            assistant_msg_id=assistant_msg_id,
        )
        if rows or time.time() >= deadline:
            return rows
        time.sleep(max(0.02, min(0.25, float(poll_interval_s or 0.1))))


def _build_doc_list_refs_render_payload(
    *,
    user_msg_id: int,
    prompt: str,
    prompt_sig: str,
    hits: list[dict],
    scores: list[float],
    used_query: str,
    used_translation: bool,
    doc_list: list[dict] | None,
    guide_mode: bool = False,
    guide_source_path: str = "",
    guide_source_name: str = "",
    allow_expensive_llm: bool = False,
) -> tuple[dict | None, str]:
    mid = int(user_msg_id or 0)
    docs = [dict(item) for item in list(doc_list or []) if isinstance(item, dict)]
    if mid <= 0:
        return None, ""
    pack = {
        "user_msg_id": mid,
        "prompt": str(prompt or "").strip(),
        "prompt_sig": str(prompt_sig or "").strip(),
        "hits": [dict(hit) for hit in list(hits or []) if isinstance(hit, dict)],
        "scores": list(scores or []),
        "used_query": str(used_query or "").strip(),
        "used_translation": bool(used_translation),
    }
    try:
        from api.reference_ui import build_doc_list_refs_payload
        from api.routers.references import _refs_pack_render_signature
    except Exception:
        return None, ""
    try:
        payload = build_doc_list_refs_payload(
            user_msg_id=mid,
            pack=pack,
            doc_list=docs,
            allow_expensive_llm=bool(allow_expensive_llm),
            allow_exact_locate=True,
            guide_mode=bool(guide_mode),
            guide_source_path=str(guide_source_path or "").strip(),
            guide_source_name=str(guide_source_name or "").strip(),
        )
    except Exception:
        return None, ""
    if not isinstance(payload, dict) or (not payload):
        return None, ""
    try:
        sig = _refs_pack_render_signature(
            user_msg_id=mid,
            pack=pack,
            guide_mode=bool(guide_mode),
            guide_source_path=str(guide_source_path or "").strip(),
            guide_source_name=str(guide_source_name or "").strip(),
        )
    except Exception:
        sig = ""
    return payload, str(sig or "").strip()


def _compact_doc_list_surface_text(text: str) -> str:
    return " ".join(str(text or "").strip().split())
