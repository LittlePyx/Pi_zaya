from __future__ import annotations

from kb.turn_performance import active_phase, measure_phase
from kb.model_call_observability import extract_provider_token_usage

from collections.abc import Sequence
import json
import os
import re
import time
from typing import Any
import urllib.request

from kb.cross_encoder_reranker import CrossEncoderReranker, Pair, PairScorer

DEFAULT_DASHSCOPE_RERANK_MODEL = "qwen3.7-text-rerank"
DEFAULT_DASHSCOPE_RERANK_URL = "https://dashscope.aliyuncs.com/compatible-api/v1/reranks"
_RERANK_REFERENCE_HEADING_RE = re.compile(
    r"(?:^|[/ >])(?:references?|bibliography|works\s+cited|literature\s+cited)(?:$|[/ >])",
    flags=re.IGNORECASE,
)


def _parse_bool_flag(raw: object) -> bool | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in {"1", "true", "yes", "on"}:
        return True
    if s in {"0", "false", "no", "off"}:
        return False
    return None


def resolve_dashscope_rerank_credentials(settings_obj: Any) -> tuple[str, str]:
    """Return (api_key, model) when DashScope is configured on text or vision route."""
    if settings_obj is None:
        return "", ""
    model = str(
        os.environ.get("KB_DASHSCOPE_RERANK_MODEL") or DEFAULT_DASHSCOPE_RERANK_MODEL
    ).strip()
    text_url = str(getattr(settings_obj, "text_base_url", "") or "").strip().lower()
    vision_url = str(getattr(settings_obj, "vision_base_url", "") or "").strip().lower()
    text_key = str(getattr(settings_obj, "text_api_key", "") or "").strip()
    vision_key = str(getattr(settings_obj, "vision_api_key", "") or "").strip()
    if "dashscope.aliyuncs.com" in text_url and text_key:
        return text_key, model
    if "dashscope.aliyuncs.com" in vision_url and vision_key:
        return vision_key, model
    return "", ""


def is_dashscope_rerank_enabled(
    settings_obj: Any,
    *,
    explicit_enabled: bool | None = None,
) -> bool:
    env_flag = _parse_bool_flag(os.environ.get("KB_DASHSCOPE_RERANK_ENABLED"))
    enabled = env_flag if env_flag is not None else bool(explicit_enabled)
    if not enabled:
        return False
    api_key, model = resolve_dashscope_rerank_credentials(settings_obj)
    return bool(api_key and model)


def build_dashscope_pair_scorer(
    *,
    api_key: str,
    model: str = DEFAULT_DASHSCOPE_RERANK_MODEL,
    endpoint_url: str = DEFAULT_DASHSCOPE_RERANK_URL,
    timeout_s: float = 3.6,
    max_doc_chars: int = 1200,
) -> PairScorer:
    """Create a PairScorer backed by DashScope's compatible /v1/reranks endpoint."""
    key = str(api_key or "").strip()
    model_name = str(model or DEFAULT_DASHSCOPE_RERANK_MODEL).strip()
    url = str(endpoint_url or DEFAULT_DASHSCOPE_RERANK_URL).strip()
    timeout_val = max(0.4, float(timeout_s or 2.4))
    doc_cap = max(120, int(max_doc_chars or 1200))

    def _score_pairs(pairs: Sequence[Pair]) -> list[float]:
        items = list(pairs or [])
        if not items:
            return []
        if not key:
            raise RuntimeError("DashScope API key missing")
        query = str(items[0][0] or "").strip()[:600]
        documents = [str(doc or "").strip()[:doc_cap] or " " for _q, doc in items]
        payload = json.dumps(
            {
                "model": model_name,
                "query": query,
                "documents": documents,
                "top_n": len(documents),
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        meter = active_phase()
        try:
            with urllib.request.urlopen(req, timeout=timeout_val) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except Exception:
            if meter:
                meter.record({}, failed=True)
            raise
        if meter:
            meter.record(extract_provider_token_usage(raw))
        rows = raw.get("results")
        if not isinstance(rows, list) and isinstance(raw.get("output"), dict):
            rows = raw["output"].get("results")
        if not isinstance(rows, list):
            raise ValueError("invalid DashScope rerank response format")
        scores: list[float | None] = [None] * len(documents)
        for row in rows:
            if not isinstance(row, dict):
                continue
            idx = row.get("index")
            rel = row.get("relevance_score")
            if isinstance(idx, int) and 0 <= idx < len(documents) and rel is not None:
                scores[idx] = float(rel)
        if any(v is None for v in scores):
            raise ValueError("incomplete DashScope rerank scores")
        return [float(v) for v in scores if v is not None]

    return _score_pairs


def maybe_rerank_hits_with_dashscope(
    query: str,
    hits: list[dict[str, Any]],
    *,
    settings_obj: Any,
    explicit_enabled: bool | None = None,
    candidate_limit: int = 24,
    protected_prefix: int = 0,
    timeout_s: float = 3.6,
    scorer_override: PairScorer | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Optionally rerank BM25/RRF candidates via qwen3.7-text-rerank, failing open on any error.

    Order-statistic score remapping keeps the original upstream BM25 score scale intact
    so downstream grouping/confidence thresholds remain invariant.
    """
    source_hits = [dict(h) for h in list(hits or []) if isinstance(h, dict)]
    q = str(query or "").strip()
    enabled = bool(scorer_override is not None) or is_dashscope_rerank_enabled(
        settings_obj, explicit_enabled=explicit_enabled
    )
    if not enabled or not q or len(source_hits) <= max(1, int(protected_prefix)) + 1:
        return source_hits, {"enabled": enabled, "applied": False}

    api_key, model_name = resolve_dashscope_rerank_credentials(settings_obj)
    raw_scorer = scorer_override or build_dashscope_pair_scorer(
        api_key=api_key,
        model=model_name or DEFAULT_DASHSCOPE_RERANK_MODEL,
        timeout_s=timeout_s,
    )

    cap = max(int(protected_prefix) + 2, int(candidate_limit))
    prot = max(0, min(len(source_hits), int(protected_prefix)))
    is_ref_window = [
        bool(_RERANK_REFERENCE_HEADING_RE.search(str(((h.get("meta") or {}) if isinstance(h.get("meta"), dict) else {}).get("heading_path") or "")))
        for h in source_hits[prot:cap]
    ]

    def _academic_aware_scorer(pairs: Sequence[Pair]) -> list[float]:
        vals = list(raw_scorer(pairs))
        return [
            float(v) * (0.25 if idx < len(is_ref_window) and is_ref_window[idx] else 1.0)
            for idx, v in enumerate(vals)
        ]

    scorer: PairScorer = _academic_aware_scorer

    # Enrich rerank text surface with heading_path while keeping original hit["text"] untouched
    prepared_hits: list[dict[str, Any]] = []
    original_texts: list[str] = []
    for hit in source_hits:
        h_copy = dict(hit)
        raw_text = str(h_copy.get("text") or "")
        original_texts.append(raw_text)
        meta = h_copy.get("meta") if isinstance(h_copy.get("meta"), dict) else {}
        heading = str(meta.get("heading_path") or "").strip()
        if heading:
            h_copy["text"] = f"[{heading}] {raw_text}"
        prepared_hits.append(h_copy)

    window_orig_scores = sorted(
        (float(h.get("score", 0.0) or 0.0) for h in source_hits[prot:cap]),
        reverse=True,
    )
    t0 = time.perf_counter()
    reranker = CrossEncoderReranker(
        scorer,
        candidate_limit=cap,
        protected_prefix=prot,
    )
    with measure_phase("rerank"):
        reranked = reranker.rerank(q, prepared_hits)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Restore verbatim hit["text"] and check if CrossEncoderReranker succeeded or failed open
    text_by_orig_obj: dict[int, str] = {
        idx: txt for idx, txt in enumerate(original_texts)
    }
    # Map verbatim text back via meta/text stripping
    for item in reranked:
        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        heading = str(meta.get("heading_path") or "").strip()
        cur_txt = str(item.get("text") or "")
        prefix = f"[{heading}] "
        if heading and cur_txt.startswith(prefix):
            item["text"] = cur_txt[len(prefix) :]
    del text_by_orig_obj

    applied = any("cross_encoder_score" in item for item in reranked[prot:cap])
    if not applied:
        return source_hits, {
            "enabled": True,
            "applied": False,
            "fallback": "fail_open_bm25",
            "elapsed_ms": elapsed_ms,
        }

    # Remap reranked window back onto the sorted upstream BM25 score envelope
    for rank_idx, item in enumerate(reranked[prot:cap]):
        ce_score = float(item.get("cross_encoder_score", 0.0) or 0.0)
        slot_score = (
            window_orig_scores[rank_idx]
            if rank_idx < len(window_orig_scores)
            else float(item.get("_pre_rerank_score", 0.0) or 0.0)
        )
        item["score"] = round(slot_score + 1e-4 * max(0.0, min(1.0, ce_score)), 6)

    return reranked, {
        "enabled": True,
        "applied": True,
        "model": model_name or DEFAULT_DASHSCOPE_RERANK_MODEL,
        "window": min(len(source_hits), cap) - prot,
        "protected_prefix": prot,
        "elapsed_ms": elapsed_ms,
    }
