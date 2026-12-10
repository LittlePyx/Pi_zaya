from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any
import unicodedata

from kb.evidence_term_mapping import evidence_alignment_tokens
from kb.numeric_condition_guard import check_claim_numeric_and_condition_support
from .citation_structure import has_citation_marker, inspect_citation_structure
from .types import AgentVerification, EvidenceStatus


_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!Fig\.)(?<!Figs\.)(?<!Eq\.)(?<!Eqs\.)(?<!Sec\.)(?<!Secs\.)(?<!Tab\.)(?<!Tabs\.)"
    r"(?<!e\.g\.)(?<!i\.e\.)(?<!et al\.)(?<!\d\.)(?<=[.!?\u3002\uff01\uff1f])\s+|\n+"
)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{1,}|[\u4e00-\u9fff]{2,}|\b\d+(?:\.\d+)?\b")
_UNICODE_HYPHEN_RE = re.compile(r"[\u2010-\u2015\u2212]")
_SOURCE_NOTICE_RE = re.compile(
    r"^(?:Note:\s*(?:local citations|no matching local knowledge-base evidence)|"
    r"(?:\u6ce8\u610f|\u6ce8|\u8bf4\u660e|\u63d0\u793a)[:\uff1a]\s*(?:\u5e26\s*\[n\]|\u672c\u5730\u77e5\u8bc6\u5e93|local|\u5f53\u524d\u6587\u672c|\u6a21\u578b\u670d\u52a1)|"
    r"\u6a21\u578b\u670d\u52a1\u6682\u65f6\u4e0d\u53ef\u7528|"
    r"The model service is temporarily unavailable)",
    flags=re.IGNORECASE,
)
_HYBRID_NOTICE_RE = re.compile(
    r"^(?:Note:\s*local citations|(?:\u6ce8\u610f|\u6ce8)[:\uff1a]\s*\u5e26\s*\[n\])",
    flags=re.IGNORECASE,
)
_EXTERNAL_BACKGROUND_PREFIX_RE = re.compile(
    r"^(?:#{1,6}\s*)?"
    r"(?:external\s+(?:context|background)|general\s+background|background|broader\s+context|context|"
    r"\u5916\u90e8\u8865\u5145|\u5916\u90e8\u80cc\u666f|\u901a\u7528\u80cc\u666f|\u80cc\u666f|\u8865\u5145\u8bf4\u660e)"
    r"\s*[:\uff1a]",
    flags=re.IGNORECASE,
)
_GENERAL_BACKGROUND_RE = re.compile(
    r"\b(?:generally|in general|typically|often|usually|background|broader literature|"
    r"outside the local|external context|common pattern|commonly)\b"
    r"|(?:\u4e00\u822c\u6765\u8bf4|\u901a\u5e38|\u5e38\u89c1|\u5b66\u672f\u4e0a|\u5916\u90e8|\u80cc\u666f|\u8865\u5145)",
    flags=re.IGNORECASE,
)
_RETRIEVAL_BOUNDARY_RE = re.compile(
    r"^(?:limits?|limitations?|evidence\s+gaps?)\s*[:\uff1a].{0,180}"
    r"(?:retrieved|provided|available|current|local|selected).{0,120}"
    r"(?:evidence|snippets?|sources?|excerpts?).{0,120}"
    r"(?:cannot|can\s+not|does\s+not|do\s+not|insufficient|missing|absent|unavailable|not\s+provide|not\s+report)"
    r"|^(?:\u9650\u5236|\u8bc1\u636e\u7f3a\u53e3)\s*[:\uff1a].{0,180}"
    r"(?:\u68c0\u7d22|\u5f53\u524d|\u73b0\u6709|\u6240\u9009|\u672c\u5730).{0,120}"
    r"(?:\u8bc1\u636e|\u7247\u6bb5|\u6765\u6e90).{0,120}"
    r"(?:\u4e0d\u8db3|\u7f3a\u5931|\u65e0\u6cd5|\u672a\u80fd|\u4e0d\u80fd|\u6ca1\u6709|\u672a\u62a5\u544a|\u672a\u63d0\u53ca)",
    flags=re.IGNORECASE,
)
_UNPREFIXED_RETRIEVAL_GAP_RE = re.compile(
    r"^(?:the\s+)?(?:current\s+|present\s+)?(?:retrieved|provided|available|selected)\s+"
    r"(?:excerpts?|snippets?|evidence|passages?)\b.{0,140}"
    r"\b(?:do\s+not|does\s+not|cannot|can\s+not)\s+(?:report|mention|provide|contain|specify|establish)\b"
    r"|^(?:\u5f53\u524d|\u73b0\u6709|\u672c\u6b21|\u6240\u9009)?(?:\u68c0\u7d22|\u68c0\u51fa)(?:\u5230\u7684)?(?:\u7247\u6bb5|\u8bc1\u636e|\u539f\u6587).{0,100}"
    r"(?:\u672a\u62a5\u544a|\u672a\u63d0\u53ca|\u672a\u63d0\u4f9b|\u672a\u5305\u542b|\u672a\u7ed9\u51fa|\u65e0\u6cd5\u786e\u8ba4|\u7f3a\u4e4f)",
    flags=re.IGNORECASE,
)
_PROCEDURAL_NEXT_STEP_RE = re.compile(
    r"^(?:next\s+steps?|follow[- ]?up)\s*[:\uff1a]\s*"
    r"(?:inspect|read|check|open|review|verify|compare|look\s+at)\b"
    r"|^(?:\u4e0b\u4e00\u6b65|\u540e\u7eed)\s*[:\uff1a]\s*"
    r"(?:\u67e5\u770b|\u68c0\u67e5|\u9605\u8bfb|\u6838\u5bf9|\u6253\u5f00|\u6bd4\u8f83|\u9a8c\u8bc1)"
    r"|^(?:if\s+you\s+(?:need|want)|to\s+(?:compare|inspect|verify)).{0,120}"
    r"(?:consider|provide|expand|search|open|inspect|compare|verify)"
    r"|^(?:\u82e5\u9700|\u5982\u9700|\u5982\u679c\u9700\u8981).{0,120}"
    r"(?:\u5efa\u8bae|\u53ef\u4ee5|\u53ef).{0,80}"
    r"(?:\u6269\u5927|\u63d0\u4f9b|\u68c0\u7d22|\u67e5\u770b|\u6253\u5f00|\u6bd4\u8f83|\u6838\u5bf9|\u9a8c\u8bc1)"
    r"|^\u5efa\u8bae.{0,80}(?:\u6587\u6863|\u539f\u6587|\u8bba\u6587|\u6587\u732e\u5e93).{0,60}"
    r"(?:\u5b9a\u4f4d|\u67e5\u770b|\u6253\u5f00|\u68c0\u7d22|\u6838\u5bf9)",
    flags=re.IGNORECASE,
)
_NONCLAIM_HEADING_RE = re.compile(
    r"^(?:executive\s+findings?|methods?(?:\s+and\s+experimental\s+comparison)?|"
    r"quantitative\s+evidence|disagreements?(?:\s+or\s+boundary\s+conditions?)?|"
    r"research\s+gaps?(?:\s+and\s+next\s+questions?)?|conclusions?|evidence|limits?|"
    r"next\s+steps?|referenced?\s+sources?|references|"
    r"\u6838\u5fc3\u7ed3\u8bba|\u65b9\u6cd5\u4e0e\u5b9e\u9a8c\u6761\u4ef6\u5bf9\u6bd4|"
    r"\u5b9a\u91cf\u8bc1\u636e|\u5206\u6b67\u6216\u9002\u7528\u8fb9\u754c|"
    r"\u7814\u7a76\u7a7a\u767d\u4e0e\u4e0b\u4e00\u6b65\u95ee\u9898|\u8bc1\u636e|\u9650\u5236|"
    r"\u4e0b\u4e00\u6b65|\u53c2\u8003\u6587\u732e)\s*[:\uff1a]?$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ClassifiedAnswerClaim:
    text: str
    kind: str
    reason: str = ""


def _clean_answer_part(part: str) -> str:
    clean = _BULLET_PREFIX_RE.sub("", str(part or "").strip())
    clean = re.sub(r"^\s*#{1,6}\s*", "", clean).strip()
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean.strip("`*_ ")


def _candidate_answer_parts(answer: str) -> list[str]:
    text = str(answer or "").strip()
    if not text:
        return []
    chunks: list[str] = []
    for part in _SENTENCE_SPLIT_RE.split(text):
        clean = _clean_answer_part(part)
        if not clean:
            continue
        if _NONCLAIM_HEADING_RE.fullmatch(clean):
            continue
        if _SOURCE_NOTICE_RE.search(clean):
            chunks.append(clean)
            continue
        if len(clean) < 12:
            continue
        if clean.endswith((":", "\uff1a")) and len(clean) < 80:
            continue
        chunks.append(clean)
    return chunks


def _hybrid_external_allowed(answer: str, *, answer_mode: str = "") -> bool:
    if str(answer_mode or "").strip() == "hybrid_local_external":
        return True
    return any(_HYBRID_NOTICE_RE.search(part) for part in _candidate_answer_parts(answer))


def _looks_like_external_background(claim: str, *, hybrid_external_allowed: bool) -> bool:
    if not hybrid_external_allowed or has_citation_marker(claim):
        return False
    text = str(claim or "").strip()
    return bool(_EXTERNAL_BACKGROUND_PREFIX_RE.search(text) or _GENERAL_BACKGROUND_RE.search(text))


def classify_answer_claims(answer: str, *, answer_mode: str = "") -> list[ClassifiedAnswerClaim]:
    """Classify answer sentences by verification scope.

    Local paper claims remain citation-checked. External background is tracked,
    but it does not lower local evidence support ratios in hybrid answers.
    """
    hybrid_allowed = _hybrid_external_allowed(answer, answer_mode=answer_mode)
    classified: list[ClassifiedAnswerClaim] = []
    for part in _candidate_answer_parts(answer):
        if _SOURCE_NOTICE_RE.search(part):
            classified.append(ClassifiedAnswerClaim(text=part, kind="source_notice", reason="source_disclosure"))
        elif _RETRIEVAL_BOUNDARY_RE.search(part) or (
            not has_citation_marker(part) and _UNPREFIXED_RETRIEVAL_GAP_RE.search(part)
        ):
            classified.append(ClassifiedAnswerClaim(text=part, kind="source_notice", reason="retrieval_evidence_boundary"))
        elif _PROCEDURAL_NEXT_STEP_RE.search(part):
            classified.append(ClassifiedAnswerClaim(text=part, kind="source_notice", reason="procedural_followup"))
        elif _looks_like_external_background(part, hybrid_external_allowed=hybrid_allowed):
            classified.append(ClassifiedAnswerClaim(text=part, kind="external_background", reason="hybrid_external_context"))
        else:
            classified.append(ClassifiedAnswerClaim(text=part, kind="local_claim", reason="local_evidence_required"))
    return classified


def split_answer_claims(answer: str) -> list[str]:
    return [item.text for item in classify_answer_claims(answer) if item.kind != "source_notice"]


def _normalize_verifier_text(value: object) -> str:
    s = str(value or "")
    if not s:
        return ""
    if not s.isascii():
        s = unicodedata.normalize("NFKC", s)
        s = _UNICODE_HYPHEN_RE.sub("-", s)
    return s


_VERIFIER_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "are",
    "was",
    "were",
    "can",
    "not",
    "via",
}


def _claim_terms(text: str) -> set[str]:
    norm = _normalize_verifier_text(text)
    if not norm:
        return set()
    terms = {
        token.lower()
        for token in _TOKEN_RE.findall(norm)
        if token.lower() not in _VERIFIER_STOPWORDS
    }
    terms.update(evidence_alignment_tokens(norm))
    terms.difference_update(_VERIFIER_STOPWORDS)
    return terms


def _source_summary(hit: dict[str, Any], *, overlap_terms: int) -> dict[str, Any]:
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    try:
        score = float(hit.get("score") or 0.0)
    except Exception:
        score = 0.0
    return {
        "source_name": str(meta.get("source_name") or meta.get("title") or "").strip(),
        "source_path": str(meta.get("source_path") or "").strip(),
        "heading_path": str(meta.get("heading_path") or meta.get("top_heading") or "").strip(),
        "score": score,
        "overlap_terms": int(overlap_terms),
        "evidence_preview": str(hit.get("text") or "").strip()[:220],
    }


def _hit_verification_text(hit: dict[str, Any]) -> str:
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    deep_snippets = " ".join(
        str(item or "").strip()
        for key in ("ref_show_snippets", "ref_snippets", "source_passages")
        for item in list(meta.get(key) or hit.get(key) or [])
        if str(item or "").strip()
    )
    return " ".join(
        part
        for part in (
            str(hit.get("text") or ""),
            str(meta.get("citation_plan_evidence_quote") or ""),
            str(meta.get("parent_context_passage") or ""),
            deep_snippets,
            str(meta.get("heading_path") or meta.get("top_heading") or ""),
        )
        if part
    )


def _matched_cited_evidence_sources(
    claim: str,
    evidence_hits: list[dict[str, Any]],
    citation_numbers: list[int],
) -> list[dict[str, Any]]:
    claim_terms = _claim_terms(claim)
    if not claim_terms:
        return []
    matches: list[dict[str, Any]] = []
    for citation_number in citation_numbers:
        hit_index = citation_number - 1
        if hit_index < 0 or hit_index >= len(evidence_hits):
            continue
        hit = evidence_hits[hit_index]
        if not isinstance(hit, dict):
            continue
        text = _hit_verification_text(hit)
        hit_terms = _claim_terms(text)
        overlap = len(claim_terms & hit_terms)
        if overlap >= 2:
            summary = _source_summary(hit, overlap_terms=overlap)
            summary["citation_index"] = citation_number
            matches.append(summary)
    matches.sort(key=lambda item: (int(item.get("overlap_terms") or 0), float(item.get("score") or 0.0)), reverse=True)
    return matches[: max(1, min(3, len(matches)))]


def _unsupported_reason(
    *,
    citation_present: bool,
    citation_numbers: list[int],
    bound_citation_count: int,
    matched_evidence_count: int,
    hit_count: int,
) -> str:
    if not citation_present:
        return "missing_citation"
    if hit_count <= 0:
        return "no_evidence_hits"
    if not citation_numbers:
        return "unbound_citation"
    if bound_citation_count < len(citation_numbers):
        return "citation_index_out_of_range"
    if matched_evidence_count <= 0:
        return "citation_evidence_mismatch"
    return ""


def assess_evidence_status(
    *,
    evidence_hit_count: int,
    total_claims: int,
    supported_claims: int,
    unsupported_claims: int,
    support_ratio: float,
) -> tuple[EvidenceStatus, list[str]]:
    """Classify answer grounding with simple, explainable thresholds."""
    hit_count = max(0, int(evidence_hit_count or 0))
    total = max(0, int(total_claims or 0))
    supported = max(0, int(supported_claims or 0))
    unsupported = max(0, int(unsupported_claims or 0))
    ratio = max(0.0, min(1.0, float(support_ratio or 0.0)))
    reasons: list[str] = []

    if hit_count <= 0:
        reasons.append("no_evidence_hits")
    if total <= 0:
        reasons.append("no_checkable_claims")
    if total > 0 and supported <= 0:
        reasons.append("no_supported_claims")
    if total > 0 and ratio < 0.5:
        reasons.append("low_support_ratio")

    if "no_evidence_hits" in reasons or "no_supported_claims" in reasons or "low_support_ratio" in reasons:
        return "insufficient", reasons

    if unsupported > 0:
        reasons.append("unsupported_claims")
    if total <= 0:
        return "needs_review", reasons
    if reasons:
        return "needs_review", reasons
    return "grounded", []


def verify_answer_citations(
    answer: str,
    evidence_hits: list[dict[str, Any]] | None = None,
    *,
    answer_mode: str = "",
) -> AgentVerification:
    hits = [h for h in list(evidence_hits or []) if isinstance(h, dict)]
    classified_claims = classify_answer_claims(answer, answer_mode=answer_mode)
    claim_rows: list[dict[str, Any]] = []
    supported = 0
    source_notice_count = len([item for item in classified_claims if item.kind == "source_notice"])
    external_background_claims = len([item for item in classified_claims if item.kind == "external_background"])
    local_claim_index = 0
    for item in classified_claims:
        if item.kind == "source_notice":
            continue
        claim = item.text
        row_index = len(claim_rows) + 1
        if item.kind == "external_background":
            claim_rows.append(
                {
                    "index": row_index,
                    "text": claim[:280],
                    "claim_text": claim[:280],
                    "claim_kind": "external_background",
                    "verification_scope": "external_background",
                    "classification_reason": item.reason,
                    "has_citation": False,
                    "citation_present": False,
                    "has_evidence_overlap": False,
                    "matched_evidence_count": 0,
                    "matched_sources": [],
                    "supported": None,
                    "unsupported_reason": "",
                }
            )
            continue
        local_claim_index += 1
        structure = inspect_citation_structure(claim, evidence_hit_count=len(hits))
        citation_present = structure.citation_present
        citation_numbers = structure.citation_numbers
        bound_citation_numbers = structure.bound_citation_numbers
        unresolved_citation_numbers = structure.unresolved_citation_numbers
        matched_sources = _matched_cited_evidence_sources(claim, hits, bound_citation_numbers) if hits else []
        matched_evidence_count = len(matched_sources)
        overlap = matched_evidence_count > 0
        is_supported = bool(
            citation_present
            and citation_numbers
            and not unresolved_citation_numbers
            and matched_evidence_count > 0
        )
        numeric_condition_reason = ""
        if is_supported and bound_citation_numbers:
            cited_texts = [
                _hit_verification_text(hits[c_num - 1])
                for c_num in bound_citation_numbers
                if 0 <= (c_num - 1) < len(hits) and isinstance(hits[c_num - 1], dict)
            ]
            num_ok, num_reason = check_claim_numeric_and_condition_support(claim, cited_texts)
            if not num_ok:
                is_supported = False
                numeric_condition_reason = num_reason
        if structure.binding == "bound" and matched_evidence_count > 0 and not numeric_condition_reason:
            citation_binding = "bound"
        elif structure.binding == "bound":
            citation_binding = "mismatch"
        elif structure.binding == "partial" and matched_evidence_count <= 0:
            citation_binding = "unresolved"
        else:
            citation_binding = structure.binding
        unsupported_reason = "" if is_supported else (
            numeric_condition_reason
            or _unsupported_reason(
                citation_present=citation_present,
                citation_numbers=citation_numbers,
                bound_citation_count=len(bound_citation_numbers),
                matched_evidence_count=matched_evidence_count,
                hit_count=len(hits),
            )
        )
        if is_supported:
            supported += 1
        claim_rows.append(
            {
                "index": row_index,
                "local_claim_index": local_claim_index,
                "text": claim[:280],
                "claim_text": claim[:280],
                "claim_kind": "local_claim",
                "verification_scope": "local_evidence",
                "classification_reason": item.reason,
                "has_citation": citation_present,
                "citation_present": citation_present,
                "citation_numbers": citation_numbers,
                "bound_citation_numbers": bound_citation_numbers,
                "unresolved_citation_numbers": unresolved_citation_numbers,
                "citation_binding": citation_binding,
                "citation_structure": structure.to_dict(),
                "has_evidence_overlap": overlap,
                "matched_evidence_count": matched_evidence_count,
                "matched_sources": matched_sources,
                "supported": is_supported,
                "unsupported_reason": unsupported_reason,
            }
        )
    local_claims = local_claim_index
    total = local_claims
    unsupported = max(0, total - supported)
    ratio = round((supported / total), 4) if total else 0.0
    evidence_status, evidence_status_reasons = assess_evidence_status(
        evidence_hit_count=len(hits),
        total_claims=total,
        supported_claims=supported,
        unsupported_claims=unsupported,
        support_ratio=ratio,
    )
    return AgentVerification(
        total_claims=total,
        supported_claims=supported,
        unsupported_claims=unsupported,
        local_claims=local_claims,
        external_background_claims=external_background_claims,
        source_notice_count=source_notice_count,
        support_ratio=ratio,
        evidence_status=evidence_status,
        evidence_hit_count=len(hits),
        evidence_status_reasons=evidence_status_reasons,
        claims=claim_rows,
    )
