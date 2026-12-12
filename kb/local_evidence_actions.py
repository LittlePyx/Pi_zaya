"""Guard local citation controls when the answer has no supporting library evidence."""

from __future__ import annotations


def _answer_allows_local_evidence_actions(
    *,
    answer_quality: dict | None,
    answer_mode: str = "",
    source_blend: str = "",
) -> bool:
    quality = dict(answer_quality or {})
    has_hits = quality.get("has_hits", quality.get("hasHits"))
    if has_hits is False or has_hits == 0:
        return False
    resolution_status = str(
        quality.get("resolution_status") or quality.get("resolutionStatus") or ""
    ).strip().lower()
    if resolution_status in {"insufficient_evidence", "not_found", "scoped_not_found"}:
        return False
    mode = str(answer_mode or "").strip().lower()
    blend = str(source_blend or "").strip().lower()
    if mode in {"external_academic_llm", "general_llm"}:
        return False
    if blend in {"external_academic", "general_llm"}:
        return False
    return True


def _strip_paper_guide_evidence_actions(paper_guide_contracts: dict | None) -> dict:
    contracts = dict(paper_guide_contracts or {})
    for key in (
        "primary_evidence",
        "citation_plan",
        "support_pack",
        "grounding_trace",
        "evidence_cards",
        "retrieval_bundle",
        "research_basket_evidence",
    ):
        contracts.pop(key, None)
    packet = (
        dict(contracts.get("render_packet") or {})
        if isinstance(contracts.get("render_packet"), dict)
        else {}
    )
    if packet:
        packet["cite_details"] = []
        packet["citation_validation"] = {}
        packet["locate_target"] = {}
        packet["reader_open"] = {}
        packet["primary_evidence"] = {}
        packet["evidence_alternatives"] = []
        contracts["render_packet"] = packet
    return contracts
