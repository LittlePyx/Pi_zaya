from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from kb.agent.citation_structure import citation_numbers as extract_citation_numbers, inspect_citation_structure
from kb.agent.runner import (
    _assess_retrieval_confidence,
    _build_scope_context,
    _clip_context_value,
    _filter_hits_by_scope,
    _selected_context_items,
    _source_variants,
    run_research_agent,
)
from kb.agent.tools import retrieve_evidence
from kb.agent.verifier import verify_answer_citations as verify_completed_answer
from kb.retriever import BM25Retriever
from kb.source_filters import is_temporary_source_path
from kb.store import _doc_index_is_ready, load_all_chunks, load_docs_index


DROP_STAGE_RECOMMENDATIONS: dict[str, str] = {
    "none": "Target evidence survived every evaluated stage of the funnel.",
    "corpus_missing": (
        "Target source/chunk is absent from db/chunks. Re-ingest the Markdown document or verify "
        "expected_source / expected_block_id / expected_terms."
    ),
    "quality_excluded": (
        "Target chunk exists on disk, but retrieval excluded it due to docs.json index readiness "
        "or chunk meta.evidence_ready=False. Inspect conversion quality Center / repair status."
    ),
    "scope_filtered": (
        "Target chunk is ready in the corpus, but active query_scope / source_paths excluded its "
        "document. Switch scope to library or add the paper to the active reader/basket scope."
    ),
    "retrieval_topk_miss": (
        "Target chunk is in scope and index-ready, but BM25 + query policy ranked it outside top_k "
        "(or zero lexical overlap). Check query translation/synonyms, heading boost, or increase top_k."
    ),
    "low_confidence_filtered": (
        "Target chunk entered raw top_k, but _assess_retrieval_confidence filtered it out due to low "
        "lexical overlap / BM25 score. Inspect query stopwords, tokenization, or confidence signals."
    ),
    "uncited_in_answer": (
        "Target chunk reached usable_hits for generation, but the answer did not cite its [n] index. "
        "Inspect prompt packing order, per-paper evidence balancing, or answer synthesis instructions."
    ),
    "verification_rejected": (
        "The answer cited the target [n] index, but verify_answer_citations marked citing claim(s) "
        "unsupported (usually <2 shared content tokens or non-claim placement). Inspect claim wording vs snippet."
    ),
}


def _chunk_meta(chunk: dict[str, Any]) -> dict[str, Any]:
    meta = chunk.get("meta")
    return meta if isinstance(meta, dict) else {}


def _chunk_identity(chunk: dict[str, Any]) -> str:
    chunk_id = str(chunk.get("id") or chunk.get("chunk_id") or "").strip()
    if chunk_id:
        return chunk_id
    meta = _chunk_meta(chunk)
    block_id = str(meta.get("block_id") or meta.get("anchor_id") or "").strip()
    source_path = str(meta.get("source_path") or "").strip()
    if source_path or block_id:
        return f"{source_path}#{block_id}:{str(chunk.get('text') or '')[:80]}"
    return str(chunk.get("text") or "")[:120]


def _compact_hit_preview(chunk: dict[str, Any], *, citation_index: int | None = None) -> dict[str, Any]:
    meta = _chunk_meta(chunk)
    row: dict[str, Any] = {
        "id": str(chunk.get("id") or chunk.get("chunk_id") or "").strip(),
        "source_name": str(meta.get("source_name") or meta.get("title") or "").strip(),
        "source_path": str(meta.get("source_path") or "").strip(),
        "heading_path": str(meta.get("heading_path") or meta.get("top_heading") or "").strip(),
        "block_id": str(meta.get("block_id") or "").strip(),
        "score": round(float(chunk.get("score") or 0.0), 4),
        "evidence_ready": meta.get("evidence_ready", True) is not False,
        "text_preview": " ".join(str(chunk.get("text") or "").split())[:200],
    }
    if citation_index is not None:
        row["citation_index"] = int(citation_index)
    return row


def _has_target_criteria(
    *,
    expected_source: str,
    expected_terms: list[str],
    expected_block_id: str,
    expected_chunk_id: str,
) -> bool:
    return bool(
        str(expected_source or "").strip()
        or [t for t in expected_terms if str(t or "").strip()]
        or str(expected_block_id or "").strip()
        or str(expected_chunk_id or "").strip()
    )


def _matches_target(
    chunk: dict[str, Any],
    *,
    expected_source: str,
    expected_terms: list[str],
    expected_block_id: str,
    expected_chunk_id: str,
) -> bool:
    if not isinstance(chunk, dict):
        return False
    if not _has_target_criteria(
        expected_source=expected_source,
        expected_terms=expected_terms,
        expected_block_id=expected_block_id,
        expected_chunk_id=expected_chunk_id,
    ):
        return True

    meta = _chunk_meta(chunk)
    if expected_chunk_id:
        cid = str(chunk.get("id") or chunk.get("chunk_id") or "").strip()
        if cid != expected_chunk_id.strip():
            return False

    if expected_block_id:
        want_block = expected_block_id.strip().lower()
        candidates = {
            str(meta.get("block_id") or "").strip().lower(),
            str(meta.get("anchor_id") or "").strip().lower(),
        }
        for block_ref in list(meta.get("block_ids") or []):
            if str(block_ref or "").strip():
                candidates.add(str(block_ref).strip().lower())
        if want_block not in candidates:
            return False

    if expected_source:
        want_variants = _source_variants(expected_source)
        chunk_variants: set[str] = set()
        for field in ("source_path", "source_name", "title", "doi", "source_sha1"):
            val = str(meta.get(field) or "").strip()
            if val:
                chunk_variants.update(_source_variants(val))
        blob = " ".join(
            str(meta.get(field) or "").replace("\\", "/").lower()
            for field in ("source_path", "source_name", "title", "doi", "source_sha1")
            if str(meta.get(field) or "").strip()
        )
        if not (want_variants & chunk_variants) and not any(v and v in blob for v in want_variants):
            return False

    clean_terms = [str(t or "").strip().lower() for t in expected_terms if str(t or "").strip()]
    if clean_terms:
        haystack = " ".join(
            [
                str(chunk.get("text") or ""),
                str(meta.get("heading_path") or ""),
                str(meta.get("top_heading") or ""),
                str(meta.get("table_metric_label") or ""),
                str(meta.get("source_name") or ""),
            ]
        ).lower()
        if not all(term in haystack for term in clean_terms):
            return False

    return True


def _resolve_effective_source_paths(
    *,
    scope_context: dict[str, Any],
    explicit_source_paths: list[str] | None,
    selected_research_context: dict[str, Any] | None,
    current_source_path: str,
) -> list[str]:
    if explicit_source_paths:
        return list(
            dict.fromkeys(
                str(item or "").strip()
                for item in explicit_source_paths
                if str(item or "").strip()
            )
        )
    scope = str(scope_context.get("query_scope") or "").strip()
    if scope == "basket":
        return [
            _clip_context_value(item.get("sourcePath") or item.get("source_path"), max_chars=1200)
            for item in _selected_context_items(selected_research_context or {})
            if _clip_context_value(item.get("sourcePath") or item.get("source_path"), max_chars=1200)
        ]
    if scope == "current_paper":
        locked = _clip_context_value(
            scope_context.get("current_source_path") or current_source_path,
            max_chars=1200,
        )
        return [locked] if locked else []
    return []


def _chunk_allowed_by_source_paths(chunk: dict[str, Any], source_paths: list[str]) -> bool:
    if not source_paths:
        return True
    allowed = set().union(*(_source_variants(p) for p in source_paths))
    chunk_src = _source_variants(_chunk_meta(chunk).get("source_path"))
    return bool(allowed & chunk_src)


def _best_bm25_rank(
    query: str,
    chunks: list[dict[str, Any]],
    target_ids: set[str],
) -> tuple[int | None, float | None]:
    if not chunks or not target_ids:
        return None, None
    retriever = BM25Retriever(chunks)
    ranked = retriever.search(query, top_k=max(1, len(chunks)))
    for rank_idx, hit in enumerate(ranked, start=1):
        if _chunk_identity(hit) in target_ids:
            return rank_idx, round(float(hit.get("score") or 0.0), 4)
    return None, None


def diagnose_evidence_funnel(
    query: str,
    *,
    db_dir: str | Path,
    expected_source: str = "",
    expected_terms: list[str] | None = None,
    expected_block_id: str = "",
    expected_chunk_id: str = "",
    query_scope: str = "",
    source_paths: list[str] | None = None,
    current_source_path: str = "",
    current_source_name: str = "",
    selected_research_context: dict[str, Any] | None = None,
    top_k: int = 6,
    answer: str | None = None,
    answer_mode: str = "",
    run_agent: bool = False,
    settings: Any = None,
) -> dict[str, Any]:
    """Diagnose stage-by-stage retention across the 5-stage Pi_zaya evidence funnel."""
    started = time.perf_counter()
    db_path = Path(db_dir).expanduser()
    terms_list = [str(item or "").strip() for item in list(expected_terms or []) if str(item or "").strip()]
    targeted = _has_target_criteria(
        expected_source=expected_source,
        expected_terms=terms_list,
        expected_block_id=expected_block_id,
        expected_chunk_id=expected_chunk_id,
    )

    def _is_match(chunk: dict[str, Any]) -> bool:
        return _matches_target(
            chunk,
            expected_source=expected_source,
            expected_terms=terms_list,
            expected_block_id=expected_block_id,
            expected_chunk_id=expected_chunk_id,
        )

    # Stage 1: Corpus & Index Quality Readiness
    docs_index = load_docs_index(db_path)
    all_chunks = load_all_chunks(db_path, include_non_ready=True)
    doc_ready_chunks = load_all_chunks(db_path, include_non_ready=False)
    evidence_ready_chunks = [
        chunk for chunk in doc_ready_chunks if _chunk_meta(chunk).get("evidence_ready") is not False
    ]

    matching_all = [c for c in all_chunks if _is_match(c)]
    matching_doc_ready = [c for c in doc_ready_chunks if _is_match(c)]
    matching_evidence_ready = [c for c in evidence_ready_chunks if _is_match(c)]

    exclusion_reasons: list[str] = []
    if matching_all and not matching_doc_ready:
        non_ready_statuses: set[str] = set()
        for chunk in matching_all:
            cid = str(chunk.get("id") or "")
            doc_id = cid.split(":", 1)[0] if ":" in cid else ""
            rec = docs_index.get(doc_id) if doc_id else None
            if not _doc_index_is_ready(rec):
                status = str((rec or {}).get("index_status") or "missing_docs_index_entry")
                non_ready_statuses.add(status)
        exclusion_reasons.append(
            f"doc_index_not_ready({','.join(sorted(non_ready_statuses)) or 'unindexed'})"
        )
    if matching_doc_ready and not matching_evidence_ready:
        exclusion_reasons.append("chunk_evidence_ready_false")

    stage1_retained = bool(matching_evidence_ready)
    stage_corpus = {
        "stage": "corpus_chunks",
        "retained": stage1_retained,
        "all_chunk_count": len(all_chunks),
        "doc_ready_chunk_count": len(doc_ready_chunks),
        "evidence_ready_chunk_count": len(evidence_ready_chunks),
        "matching_all_count": len(matching_all),
        "matching_doc_ready_count": len(matching_doc_ready),
        "matching_evidence_ready_count": len(matching_evidence_ready),
        "exclusion_reasons": exclusion_reasons,
        "sample_matches": [_compact_hit_preview(c) for c in (matching_evidence_ready or matching_all)[:3]],
    }

    # Scope resolution matching kb/agent/runner.py
    effective_context = selected_research_context
    if effective_context is None and source_paths and str(query_scope or "").strip().lower() in {"basket", "shelf", "selected"}:
        effective_context = {"items": [{"source_path": p} for p in source_paths if str(p or "").strip()]}

    scope_context = _build_scope_context(
        query_scope=query_scope,
        selected_research_context=effective_context,
        current_source_path=current_source_path,
        current_source_name=current_source_name,
        source="evidence_funnel_diagnoser",
    )
    effective_source_paths = _resolve_effective_source_paths(
        scope_context=scope_context,
        explicit_source_paths=source_paths,
        selected_research_context=effective_context,
        current_source_path=current_source_path,
    )

    in_source_path_matches = [
        c for c in matching_evidence_ready if _chunk_allowed_by_source_paths(c, effective_source_paths)
    ]
    in_scope_matches, pre_scope_meta = _filter_hits_by_scope(
        in_source_path_matches,
        scope_context=scope_context,
        selected_research_context=effective_context,
    )
    scope_blocked_before_retrieval = bool(
        stage1_retained
        and (effective_source_paths or pre_scope_meta.get("active"))
        and not in_scope_matches
    )

    # Stage 2: Raw Retrieval (top_k)
    limit = max(1, min(20, int(top_k or 6)))
    if evidence_ready_chunks:
        retrieval_result = retrieve_evidence(
            query,
            db_dir=db_path,
            settings=settings,
            top_k=limit,
            source_paths=effective_source_paths or None,
        )
    else:
        retrieval_result = {
            "hits": [],
            "scores": [],
            "used_query": query,
            "used_translation": False,
            "query_variants": [],
        }

    raw_hits = [hit for hit in list(retrieval_result.get("hits") or []) if isinstance(hit, dict)]
    matching_raw_hits = [hit for hit in raw_hits if _is_match(hit)]

    scoped_pool = [
        c for c in evidence_ready_chunks if _chunk_allowed_by_source_paths(c, effective_source_paths)
    ]
    target_ids = {_chunk_identity(c) for c in in_scope_matches}
    best_scoped_rank, best_scoped_score = _best_bm25_rank(query, scoped_pool, target_ids)
    unscoped_target_ids = {_chunk_identity(c) for c in matching_evidence_ready}
    best_unscoped_rank, best_unscoped_score = _best_bm25_rank(
        query,
        evidence_ready_chunks,
        unscoped_target_ids,
    )

    temporary_filtered_matches = [
        c
        for c in in_scope_matches
        if not effective_source_paths
        and is_temporary_source_path(str(_chunk_meta(c).get("source_path") or ""))
    ]
    stage2_retained = bool(matching_raw_hits)
    stage_retrieval = {
        "stage": "raw_retrieval",
        "retained": stage2_retained,
        "top_k": limit,
        "effective_query_scope": scope_context.get("query_scope"),
        "effective_source_paths": effective_source_paths,
        "used_query": retrieval_result.get("used_query") or query,
        "used_translation": bool(retrieval_result.get("used_translation")),
        "query_variants": list(retrieval_result.get("query_variants") or []),
        "raw_hit_count": len(raw_hits),
        "matching_raw_hit_count": len(matching_raw_hits),
        "scope_blocked_before_retrieval": scope_blocked_before_retrieval,
        "temporary_source_filtered_count": len(temporary_filtered_matches),
        "best_in_scope_bm25_rank": best_scoped_rank,
        "best_in_scope_bm25_score": best_scoped_score,
        "best_unscoped_bm25_rank": best_unscoped_rank,
        "best_unscoped_bm25_score": best_unscoped_score,
        "matching_raw_hits": [_compact_hit_preview(h) for h in matching_raw_hits[:4]],
    }

    # Stage 3: Scope Filter & Retrieval Confidence Gate
    scoped_hits, scope_filter = _filter_hits_by_scope(
        raw_hits,
        scope_context=scope_context,
        selected_research_context=effective_context,
    )
    matching_scoped_hits = [hit for hit in scoped_hits if _is_match(hit)]
    confidence = _assess_retrieval_confidence(
        query,
        scoped_hits,
        scope_context=scope_context,
    )
    usable_hits = [hit for hit in list(confidence.get("usable_hits") or []) if isinstance(hit, dict)]
    matching_usable_indices = [
        idx for idx, hit in enumerate(usable_hits, start=1) if _is_match(hit)
    ]
    matching_usable_hits = [usable_hits[idx - 1] for idx in matching_usable_indices]

    stage3_retained = bool(matching_usable_hits)
    stage_gate = {
        "stage": "scope_and_confidence_gate",
        "retained": stage3_retained,
        "scope_filter": scope_filter,
        "scoped_hit_count": len(scoped_hits),
        "matching_scoped_hit_count": len(matching_scoped_hits),
        "confidence_level": confidence.get("level"),
        "confidence_reasons": list(confidence.get("reasons") or []),
        "usable_hit_count": len(usable_hits),
        "matching_usable_hit_count": len(matching_usable_hits),
        "matching_usable_citation_indices": matching_usable_indices,
        "signals": list(confidence.get("signals") or [])[:6],
        "matching_usable_hits": [
            _compact_hit_preview(usable_hits[idx - 1], citation_index=idx)
            for idx in matching_usable_indices[:4]
        ],
    }

    # Optional live/offline agent run if requested
    evaluated_answer = answer
    evaluated_answer_mode = str(answer_mode or "").strip()
    agent_run_summary: dict[str, Any] | None = None
    if run_agent and evaluated_answer is None:
        agent_payload = run_research_agent(
            query,
            db_dir=db_path,
            settings=settings,
            top_k=limit,
            query_scope=query_scope,
            selected_research_context=effective_context,
            current_source_path=current_source_path,
            current_source_name=current_source_name,
        )
        evaluated_answer = str(agent_payload.get("answer") or "")
        trace_dict = agent_payload.get("agent_trace") if isinstance(agent_payload.get("agent_trace"), dict) else {}
        trace_ctx = trace_dict.get("context") if isinstance(trace_dict.get("context"), dict) else {}
        if not evaluated_answer_mode:
            evaluated_answer_mode = str(trace_ctx.get("answer_mode") or "").strip()
        agent_run_summary = {
            "question_type": trace_dict.get("question_type"),
            "answer_mode": evaluated_answer_mode,
            "evidence_status": ((trace_dict.get("verification") or {}) if isinstance(trace_dict.get("verification"), dict) else {}).get("evidence_status"),
        }

    answer_evaluated = evaluated_answer is not None
    stage_citation_usage: dict[str, Any]
    stage_verification: dict[str, Any]

    if answer_evaluated:
        answer_text = str(evaluated_answer or "")
        structure = inspect_citation_structure(answer_text, evidence_hit_count=len(usable_hits))
        all_cited_numbers = extract_citation_numbers(answer_text, limit=64)
        in_range_cited_numbers = [
            num for num in all_cited_numbers if 1 <= int(num) <= len(usable_hits)
        ]
        if targeted:
            cited_target_indices = [
                idx for idx in matching_usable_indices if idx in set(all_cited_numbers)
            ]
        else:
            cited_target_indices = list(in_range_cited_numbers)

        stage4_retained = bool(stage3_retained and cited_target_indices)
        stage_citation_usage = {
            "stage": "answer_citation_usage",
            "evaluated": True,
            "retained": stage4_retained,
            "citation_binding": structure.binding,
            "all_cited_indices": all_cited_numbers,
            "in_range_cited_indices": in_range_cited_numbers,
            "matching_usable_citation_indices": matching_usable_indices,
            "cited_matching_indices": cited_target_indices,
        }

        verification = verify_completed_answer(
            answer_text,
            usable_hits,
            answer_mode=evaluated_answer_mode,
        )
        verification_dict = verification.to_dict()
        claim_results = list(verification_dict.get("claims") or [])
        target_set = set(cited_target_indices)
        citing_claims = [
            claim
            for claim in claim_results
            if target_set & {int(n) for n in list(claim.get("citation_numbers") or [])}
        ]
        supported_citing_claims = [
            claim for claim in citing_claims if bool(claim.get("supported"))
        ]
        unsupported_reasons = sorted(
            {
                str(claim.get("unsupported_reason") or "").strip()
                for claim in citing_claims
                if not bool(claim.get("supported")) and str(claim.get("unsupported_reason") or "").strip()
            }
        )
        if stage4_retained and not citing_claims:
            unsupported_reasons.append("citation_outside_checkable_local_claim")

        if targeted:
            stage5_retained = bool(stage4_retained and supported_citing_claims)
        else:
            stage5_retained = bool(
                stage4_retained
                and int(verification.supported_claims or 0) > 0
                and str(verification.evidence_status) != "insufficient"
            )

        stage_verification = {
            "stage": "claim_verification_retention",
            "evaluated": True,
            "retained": stage5_retained,
            "evidence_status": verification.evidence_status,
            "total_claims": verification.total_claims,
            "supported_claims": verification.supported_claims,
            "unsupported_claims": verification.unsupported_claims,
            "support_ratio": verification.support_ratio,
            "citing_claim_count": len(citing_claims),
            "supported_citing_claim_count": len(supported_citing_claims),
            "unsupported_reasons": unsupported_reasons,
            "citing_claims": citing_claims[:6],
        }
    else:
        stage_citation_usage = {
            "stage": "answer_citation_usage",
            "evaluated": False,
            "retained": None,
            "matching_usable_citation_indices": matching_usable_indices,
        }
        stage_verification = {
            "stage": "claim_verification_retention",
            "evaluated": False,
            "retained": None,
        }

    # Pinpoint exact first_drop_stage
    if not matching_all:
        first_drop_stage = "corpus_missing"
    elif not matching_evidence_ready:
        first_drop_stage = "quality_excluded"
    elif scope_blocked_before_retrieval:
        first_drop_stage = "scope_filtered"
    elif not matching_raw_hits:
        first_drop_stage = "retrieval_topk_miss"
    elif not matching_scoped_hits:
        first_drop_stage = "scope_filtered"
    elif not matching_usable_hits:
        first_drop_stage = "low_confidence_filtered"
    elif answer_evaluated and not stage_citation_usage["retained"]:
        first_drop_stage = "uncited_in_answer"
    elif answer_evaluated and not stage_verification["retained"]:
        first_drop_stage = "verification_rejected"
    else:
        first_drop_stage = "none"

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return {
        "ok": first_drop_stage == "none",
        "mode": "targeted" if targeted else "general_query",
        "query": query,
        "db_dir": str(db_path),
        "target": {
            "expected_source": expected_source,
            "expected_terms": terms_list,
            "expected_block_id": expected_block_id,
            "expected_chunk_id": expected_chunk_id,
        },
        "first_drop_stage": first_drop_stage,
        "recommended_action": DROP_STAGE_RECOMMENDATIONS.get(first_drop_stage, ""),
        "answer_evaluated": answer_evaluated,
        "elapsed_ms": elapsed_ms,
        "agent_run": agent_run_summary,
        "stages": [
            stage_corpus,
            stage_retrieval,
            stage_gate,
            stage_citation_usage,
            stage_verification,
        ],
    }
