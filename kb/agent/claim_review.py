"""Additional local checks on the *cited* passages of a completed answer.

The frozen lexical verifier remains independently reproducible. A veto here
requests a human check; passing these checks does not establish entailment.
"""

from __future__ import annotations

import re
from typing import Any

from kb.claim_polarity_guard import claim_polarity_conflicts, explicit_operation_conflict
from kb.claim_quantity_review import copied_value_changed, exact_quantity_unverified, quantities_swap_conditions
from kb.evidence_precision import cited_passage, claim_granularity, opposite_proposition
from kb.numeric_condition_guard import check_claim_numeric_and_condition_support

from .types import AgentVerification
from .verifier import (
    _claim_terms,
    _matched_cited_evidence_sources,
    assess_evidence_status,
    classify_answer_claims,
    verify_answer_citations as _lexical_verification,
)

_MARKER = re.compile(r"\[R?\d+(?:\s*[-–,，]\s*R?\d+)*\](?:\(#[^)]*\))?", re.I)


def _review_reason(claim: str, passages: list[str], *, literal: bool) -> str:
    from kb.evidence_binding import explicit_claim_relations_covered

    plain = _MARKER.sub("", claim).strip()
    plain = re.sub(r"\s+([.。!?！？])", r"\1", plain)
    if any(opposite_proposition(plain, part) for part in passages):
        return "claim_polarity_mismatch"
    if literal:
        return ""
    evidence = "\n".join(passages)
    if claim_polarity_conflicts(plain, evidence) or explicit_operation_conflict(plain, evidence):
        return "claim_polarity_mismatch"
    terms = _claim_terms(plain)
    if not any(len(terms & _claim_terms(part)) >= 2 for part in passages):
        return "claim_passage_missing"
    if quantities_swap_conditions(plain, evidence):
        return "numeric_condition_mismatch"
    if exact_quantity_unverified(plain, evidence):
        return "claim_quantity_unverified"
    ok, reason = check_claim_numeric_and_condition_support(claim, passages)
    if not ok:
        return reason
    if copied_value_changed(plain, passages):
        return "claim_quantity_unverified"
    if not explicit_claim_relations_covered(plain, evidence):
        return "claim_relation_unverified"
    return ""


def verify_answer_citations(
    answer: str, evidence_hits: list[dict[str, Any]] | None = None, *, answer_mode: str = "",
) -> AgentVerification:
    hits = [h for h in evidence_hits or [] if isinstance(h, dict)]
    report = _lexical_verification(answer, hits, answer_mode=answer_mode)
    if not hits:
        return report
    # Long claims are truncated in the display payload. Never verify a prefix.
    full = None
    if any(len(row["text"]) == 280 for row in report.claims):
        full = [c.text for c in classify_answer_claims(answer, answer_mode=answer_mode) if c.kind != "source_notice"]
    for position, row in enumerate(report.claims):
        sources = row.get("matched_sources") or []
        if not sources:
            continue
        claim = full[position] if full else row["text"]
        # The frozen control shows three sources. Apply the review to every
        # explicitly bound, matching passage, including a fourth counterexample.
        if len(sources) == 3:
            seen = {source["citation_index"] for source in sources}
            for idx in row["bound_citation_numbers"]:
                if idx not in seen:
                    sources.extend(_matched_cited_evidence_sources(claim, hits, [idx]))
                    seen.add(idx)
            row["matched_evidence_count"] = len(sources)
        passages = []
        for source in sources:
            hit = hits[source["citation_index"] - 1]
            meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
            text = cited_passage(hit)
            passages.append(text)
            source["evidence_preview"] = text[:220]
            for key in ("page_start", "page_end"):
                if meta.get(key):
                    source[key] = meta[key]
        if row["supported"] is not True:
            continue
        granularity = claim_granularity(claim, hits, sources)
        reason = _review_reason(claim, passages, literal=granularity == "verbatim")
        if not reason:
            row["granularity"] = granularity
            continue
        row.update(supported=False, unsupported_reason=reason, citation_binding="mismatch")
        report.supported_claims -= 1
        report.unsupported_claims += 1
    if report.total_claims:
        report.support_ratio = round(report.supported_claims / report.total_claims, 4)
        report.evidence_status, report.evidence_status_reasons = assess_evidence_status(
            evidence_hit_count=len(hits), total_claims=report.total_claims,
            supported_claims=report.supported_claims, unsupported_claims=report.unsupported_claims,
            support_ratio=report.support_ratio,
        )
    return report
