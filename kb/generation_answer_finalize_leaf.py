from __future__ import annotations

from kb.source_passage_evidence import (
    bind_source_passage_primary,
    citation_plan_locator_quote,
)
from kb.direct_question_evidence import attach_direct_source_evidence
import re
import time
from kb.evidence_term_mapping import evidence_alignment_tokens
from kb.paper_guide_retrieval_runtime import (
    _paper_guide_requested_relation_anchors,
    _paper_guide_semantic_query_terms,
    _paper_guide_source_relation_anchors,
)


_CITE_CANON_RE = re.compile(
    r"\[\[\s*CITE\s*:\s*([A-Za-z0-9_-]{4,24})\s*:\s*(\d{1,4})\s*\]\]",
    re.IGNORECASE,
)
_STRUCT_CITE_SINGLE_RE = re.compile(
    r"(?<!\[)\[\s*CITE\s*:\s*([A-Za-z0-9_-]{4,24})(?:\s*:\s*(\d{1,4}))?\s*\](?!\])",
    re.IGNORECASE,
)
_STRUCT_CITE_SID_ONLY_RE = re.compile(
    r"\[\[\s*CITE\s*:\s*([A-Za-z0-9_-]{4,24})\s*\]\]",
    re.IGNORECASE,
)
_NEGATIVE_BOUNDARY_PROMPT_RE = re.compile(
    r"(?i)\b(?:worth\s+(?:reading|opening)|related|relationship|relevant|fit)\b|"
    r"(?:\u5173\u7cfb.{0,8}\u5927|\u503c\u5f97.{0,12}(?:\u8bfb|\u770b)|"
    r"\u4e00\u8d77\u8bfb|\u76f8\u5173(?:\u6027)?|\u53c2\u8003\u4ef7\u503c)"
)
_NEGATIVE_BOUNDARY_ANSWER_RE = re.compile(
    r"(?i)\b(?:not\s+worth|not\s+closely\s+related|unrelated|low\s+relevance)\b|"
    r"(?:\u5173\u7cfb\u4e0d\u5927|\u4e0d\u5efa\u8bae|\u6ca1\u6709.{0,8}\u4ea4\u96c6|"
    r"\u53c2\u8003\u4ef7\u503c.{0,8}\u4f4e|\u4ef7\u503c.{0,8}\u4f4e|\u4e0d\u503c\u5f97)"
)


def _citation_plan_source_keys(raw: dict | None) -> set[str]:
    """Return stable private/public source aliases for a plan slot or answer hit."""

    if not isinstance(raw, dict):
        return set()
    values: list[object] = []
    for payload in (
        raw,
        raw.get("meta") if isinstance(raw.get("meta"), dict) else {},
        raw.get("ui_meta") if isinstance(raw.get("ui_meta"), dict) else {},
    ):
        if not isinstance(payload, dict):
            continue
        values.extend(
            payload.get(key)
            for key in ("source_path", "sourcePath", "source_name", "sourceName", "display_name")
        )
    keys: set[str] = set()
    for value in values:
        normalized = str(value or "").strip().replace("\\", "/").lower().split("?", 1)[0]
        if not normalized:
            continue
        parts = [part for part in normalized.split("/") if part]
        if len(parts) >= 2:
            keys.add(f"path:{'/'.join(parts[-2:])}")
        filename = parts[-1] if parts else normalized
        stem = re.sub(r"(?:\.(?:en|zh))?\.md$|\.pdf$", "", filename, flags=re.IGNORECASE)
        stem = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", stem).strip()
        if len(stem) >= 4:
            keys.add(f"name:{stem}")
    return keys


def _citation_plan_slot_hit_numbers(slot: dict, answer_hits: list[dict] | None) -> list[int]:
    """Resolve a plan slot against the current hit order, preferring source identity."""

    hits = [hit if isinstance(hit, dict) else {} for hit in list(answer_hits or [])]
    candidate_numbers: list[int] = []
    for raw_number in list(slot.get("candidate_hits") or []):
        try:
            number = int(raw_number)
        except (TypeError, ValueError):
            continue
        if number > 0 and number not in candidate_numbers:
            candidate_numbers.append(number)
    if not hits:
        return candidate_numbers

    wanted_keys = _citation_plan_source_keys(slot)
    if wanted_keys:
        matching_numbers = [
            index
            for index, hit in enumerate(hits, start=1)
            if wanted_keys.intersection(_citation_plan_source_keys(hit))
        ]
        if matching_numbers:
            if len(matching_numbers) == 1:
                return matching_numbers
            # A plan may contain a precise no-candidate method slot plus one or
            # more coarse same-paper retrieval slots.  Candidate numbers were
            # assigned before evidence alignment, so a still-same-source number
            # can nevertheless point at the wrong passage (for example a table
            # instead of the abstract).  Resolve all same-source occurrences by
            # heading and evidence overlap instead of blindly preserving that
            # stale passage number.  This also prevents the same abstract quote
            # from being copied onto two hits and becoming non-unique at the
            # final claim-evidence gate.
            wanted_heading = str(
                slot.get("heading_path") or slot.get("headingPath") or ""
            ).strip().lower()
            wanted_evidence = str(
                slot.get("evidence_quote") or slot.get("evidenceQuote") or ""
            ).strip()
            wanted_tokens = evidence_alignment_tokens(wanted_evidence)

            def _match_score(number: int) -> tuple[int, int, int]:
                hit = hits[number - 1]
                meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
                heading = str(
                    (meta or {}).get("heading_path")
                    or (meta or {}).get("ref_best_heading_path")
                    or ""
                ).strip().lower()
                hit_tokens = evidence_alignment_tokens(
                    " ".join(
                        [
                            str(hit.get("text") or ""),
                            str((meta or {}).get("evidence_quote") or ""),
                        ]
                    )
                )
                heading_score = 2 if wanted_heading and heading == wanted_heading else 0
                return (heading_score, len(wanted_tokens & hit_tokens), -number)

            best_number = max(matching_numbers, key=_match_score)
            # Finalization can temporarily project the same verified plan quote
            # onto another occurrence from the paper.  When that creates an
            # exact alignment tie, keep the plan's explicit candidate number;
            # choosing the earliest duplicate would make the visible marker
            # point back to a neighboring retrieval paragraph.  A genuinely
            # better-aligned occurrence still replaces a stale candidate.
            matching_candidates = [
                number for number in candidate_numbers if number in matching_numbers
            ]
            if matching_candidates:
                best_candidate = max(matching_candidates, key=_match_score)
                candidate_score = _match_score(best_candidate)
                candidate_overlap = int(candidate_score[1])
                high_candidate_coverage = bool(
                    wanted_tokens
                    and candidate_overlap >= max(
                        3,
                        int(0.6 * len(wanted_tokens)),
                    )
                )
                if (
                    high_candidate_coverage
                    or candidate_score[:2] >= _match_score(best_number)[:2]
                ):
                    return [best_candidate]
            return [best_number]

    return [number for number in candidate_numbers if 0 < number <= len(hits)]


def _citation_plan_with_resolved_hit_numbers(
    citation_plan: dict | None,
    *,
    answer_hits: list[dict] | None,
) -> dict:
    """Bind preflight-only System-A slots after final hit order is known."""

    plan = dict(citation_plan or {}) if isinstance(citation_plan, dict) else {}
    hits = [dict(hit) for hit in list(answer_hits or []) if isinstance(hit, dict)]
    if not plan or not hits:
        return plan
    resolved_slots: list[object] = []
    for raw_slot in list(plan.get("slots") or []):
        if not isinstance(raw_slot, dict):
            resolved_slots.append(raw_slot)
            continue
        slot = dict(raw_slot)
        if str(slot.get("preferred_system") or "").strip().lower() == "system_a":
            numbers = _citation_plan_slot_hit_numbers(slot, hits)
            if numbers:
                slot["candidate_hits"] = [int(numbers[0])]
        resolved_slots.append(slot)
    plan["slots"] = resolved_slots
    return plan


def _strict_comparison_system_a_numbers(
    citation_plan: dict | None,
    answer_hits: list[dict] | None = None,
) -> set[int] | None:
    if not isinstance(citation_plan, dict):
        return None
    system_a_slots = [
        slot
        for slot in list(citation_plan.get("slots") or [])
        if isinstance(slot, dict)
        and str(slot.get("preferred_system") or "").strip().lower() == "system_a"
    ]
    source_groups: set[str] = set()
    for slot in system_a_slots:
        source_keys = _citation_plan_source_keys(slot)
        path_keys = sorted(key for key in source_keys if key.startswith("path:"))
        name_keys = sorted(key for key in source_keys if key.startswith("name:"))
        primary_source_key = (path_keys or name_keys or [""])[0]
        if primary_source_key:
            source_groups.add(primary_source_key)
    intent = str(citation_plan.get("intent") or "").strip().lower()
    # A model may call a within-paper benefit/risk answer a "comparison".
    # Exact-hit allowlisting is safe only when the plan identifies at least two
    # distinct papers. Preserve the legacy intent-only behavior for old plans
    # that carry no source identity at all.
    if source_groups:
        if len(source_groups) < 2:
            return None
    elif intent != "comparison":
        return None
    budget = citation_plan.get("budget") if isinstance(citation_plan.get("budget"), dict) else {}
    try:
        limit = max(0, int((budget or {}).get("system_a") or 0))
    except (TypeError, ValueError):
        limit = 0
    if limit <= 0:
        return set()
    numbers: set[int] = set()
    used_slots = 0
    for raw_slot in system_a_slots:
        if used_slots >= limit:
            break
        used_slots += 1
        numbers.update(_citation_plan_slot_hit_numbers(raw_slot, answer_hits))
    return numbers


def _planned_grounded_system_a_numbers(
    citation_plan: dict | None,
    answer_hits: list[dict] | None = None,
) -> set[int] | None:
    """Return the numeric hits that the visible System-A plan can render.

    The final claim gate must use the same allowlist as citation rendering.
    Otherwise a model marker can be rebound to an unplanned retrieval hit,
    pass the runtime audit, and then disappear from the user-visible answer.
    """

    if not isinstance(citation_plan, dict):
        return None
    slots = [
        slot
        for slot in list(citation_plan.get("slots") or [])
        if isinstance(slot, dict)
        and str(slot.get("preferred_system") or "").strip().lower() == "system_a"
        and bool(
            str(slot.get("evidence_quote") or slot.get("evidenceQuote") or "").strip()
        )
    ]
    if not slots:
        return None
    budget = citation_plan.get("budget") if isinstance(citation_plan.get("budget"), dict) else {}
    try:
        limit = (
            max(0, int(budget.get("system_a") or 0))
            if "system_a" in budget
            else len(slots)
        )
    except (TypeError, ValueError):
        limit = len(slots)
    numbers: set[int] = set()
    for slot in slots[:limit]:
        numbers.update(_citation_plan_slot_hit_numbers(slot, answer_hits))
    return numbers


def _claim_evidence_hits_with_citation_plan(
    answer_hits: list[dict] | None,
    citation_plan: dict | None,
) -> list[dict]:
    """Overlay verified plan sentences onto their canonical answer hits.

    The citation-plan selector can relocate a source to a much more precise
    sentence than the retrieval hit used during generation. Claim auditing must
    evaluate the same evidence that the renderer will show; otherwise a valid
    numeric or compound claim can be deleted merely because the earlier hit was
    broader.
    """

    merged = [dict(hit) if isinstance(hit, dict) else {} for hit in list(answer_hits or [])]
    if not merged or not isinstance(citation_plan, dict):
        return merged
    quotes_by_index: dict[int, list[str]] = {}
    audit_quotes_by_index: dict[int, list[str]] = {}
    slots_by_index: dict[int, list[dict]] = {}
    for slot in list(citation_plan.get("slots") or []):
        if not isinstance(slot, dict):
            continue
        if str(slot.get("preferred_system") or "").strip().lower() != "system_a":
            continue
        quote = str(slot.get("evidence_quote") or slot.get("evidenceQuote") or "").strip()
        if not quote:
            continue
        for number in _citation_plan_slot_hit_numbers(slot, merged):
            index = int(number) - 1
            if 0 <= index < len(merged):
                quotes_by_index.setdefault(index, []).append(quote)
                audit_quotes_by_index.setdefault(index, []).extend(
                    [
                        quote,
                        *[
                            str(item or "").strip()
                            for item in list(
                                slot.get("source_evidence_quotes")
                                or slot.get("sourceEvidenceQuotes")
                                or []
                            )
                            if str(item or "").strip()
                        ],
                    ]
                )
                slots_by_index.setdefault(index, []).append(slot)
    for index, quotes in quotes_by_index.items():
        hit = dict(merged[index])
        # The renderer exposes the citation-plan sentence, not the broader
        # retrieval chunk.  Audit against that same user-visible evidence so a
        # nearby paragraph cannot make an unsupported card look grounded.
        evidence_parts = list(dict.fromkeys(quotes))
        hit["text"] = "\n".join(part for part in evidence_parts if part)
        meta = dict(hit.get("meta") or {}) if isinstance(hit.get("meta"), dict) else {}
        audit_quotes = list(
            dict.fromkeys(audit_quotes_by_index.get(index, quotes))
        )
        meta["citation_plan_evidence_quotes"] = audit_quotes
        meta["citation_plan_full_evidence_quote"] = "\n".join(audit_quotes)
        # The plan sentence carries the authoritative paper identity.  Keep it
        # with the overlaid quote so claim auditing can distinguish adjacent
        # hits from different papers even when retrieval omitted source_name.
        matched_slots = list(slots_by_index.get(index, []))
        for slot in matched_slots:
            source_name = str(
                slot.get("source_name") or slot.get("sourceName") or ""
            ).strip()
            source_path = str(
                slot.get("source_path") or slot.get("sourcePath") or ""
            ).strip()
            if source_name and not str(meta.get("source_name") or "").strip():
                meta["source_name"] = source_name
            if source_path and not str(meta.get("source_path") or "").strip():
                meta["source_path"] = source_path
        # Persist the same plan-selected evidence and locator that the claim
        # auditor used.  The message renderer later reconstructs System-A
        # links from canonical_hit_evidence; leaving the earlier broad/title
        # hit here makes a valid final citation look unsupported and can send
        # the card to a neighboring result paragraph instead of the selected
        # source section.
        locator_slot = max(
            matched_slots,
            key=lambda slot: (
                int(bool(str(slot.get("block_id") or slot.get("blockId") or "").strip()))
                + int(bool(str(slot.get("anchor_id") or slot.get("anchorId") or "").strip())),
                int(slot.get("page_start") or slot.get("pageStart") or 0) > 0,
                bool(str(slot.get("heading_path") or slot.get("headingPath") or "").strip()),
            ),
        )
        evidence_text = citation_plan_locator_quote(locator_slot, matched_slots)
        heading_path = str(
            locator_slot.get("heading_path") or locator_slot.get("headingPath") or ""
        ).strip()
        block_id = str(
            locator_slot.get("block_id") or locator_slot.get("blockId") or ""
        ).strip()
        anchor_id = str(
            locator_slot.get("anchor_id") or locator_slot.get("anchorId") or ""
        ).strip()
        anchor_kind = str(
            locator_slot.get("anchor_kind") or locator_slot.get("anchorKind") or "paragraph"
        ).strip()
        page_start = int(locator_slot.get("page_start") or locator_slot.get("pageStart") or 0)
        page_end = int(
            locator_slot.get("page_end")
            or locator_slot.get("pageEnd")
            or page_start
            or 0
        )
        meta["evidence_quote"] = evidence_text
        if heading_path:
            meta["heading_path"] = heading_path
        if block_id:
            meta["block_id"] = block_id
        if anchor_id:
            meta["anchor_id"] = anchor_id
        if anchor_kind:
            meta["anchor_kind"] = anchor_kind
        if page_start > 0:
            meta["page_start"] = page_start
            meta["page_end"] = page_end or page_start
        primary_evidence = {
            key: value
            for key, value in {
                "source_path": str(meta.get("source_path") or "").strip(),
                "source_name": str(meta.get("source_name") or "").strip(),
                "heading_path": heading_path,
                "snippet": evidence_text,
                "highlight_snippet": evidence_text,
                "block_id": block_id,
                "anchor_id": anchor_id,
                "anchor_kind": anchor_kind,
                "page_start": page_start,
                "page_end": page_end or page_start,
                "selection_reason": "citation_plan_evidence_overlay",
                "strict_locate": bool(block_id or anchor_id),
            }.items()
            if value not in (None, "", [], {})
        }
        if primary_evidence:
            meta["primary_evidence"] = dict(primary_evidence)
            ui_meta = (
                dict(hit.get("ui_meta") or {})
                if isinstance(hit.get("ui_meta"), dict)
                else {}
            )
            ui_meta["primary_evidence"] = dict(primary_evidence)
            if heading_path:
                ui_meta["heading_path"] = heading_path
            if page_start > 0:
                ui_meta["page_start"] = page_start
                ui_meta["page_end"] = page_end or page_start
            hit["ui_meta"] = ui_meta
        hit["meta"] = meta
        merged[index] = hit
    return merged


_DISTINCT_EVIDENCE_FACETS_RE = re.compile(
    r"(?i)(?:\u5206\u522b|\u5206(?:[\u4e00-\u5341\u4e24\d]+)(?:\u90e8\u5206|\u70b9)|"
    r"\u5404\u81ea|\u9010\u4e00|respectively|each\s+(?:part|aspect|point))"
)


def _citation_plan_with_late_evidence_cards(
    citation_plan: dict | None,
    *,
    evidence_cards: list[dict] | None,
    support_slots: list[dict] | None = None,
    answer_hits: list[dict] | None,
    prompt: str = "",
) -> dict:
    """Refresh a multi-facet plan with precise evidence found after retrieval.

    Paper-guide source scanning can discover the requested method paragraphs
    after the initial retrieval-time citation plan has already been built.  If
    that plan keeps only a broad abstract, the final claim/evidence gate can
    delete a valid second facet even though it has an exact source block.  For
    explicit multi-part questions, promote the scanner's ordered, block-bound
    cards into System A while preserving the public one-paper citation number.
    """

    plan = attach_direct_source_evidence(citation_plan, answer_hits)
    if not plan or not _DISTINCT_EVIDENCE_FACETS_RE.search(str(prompt or "")):
        return plan
    requested_relations = {
        relation
        for relation in _paper_guide_requested_relation_anchors(
            set(_paper_guide_semantic_query_terms(str(prompt or "")))
        )
        if not relation.endswith("_reference")
    }
    authoritative_relation_slots = [
        dict(slot)
        for slot in list(plan.get("slots") or [])
        if isinstance(slot, dict)
        and str(
            slot.get("evidence_selection_reason")
            or slot.get("evidenceSelectionReason")
            or ""
        ).strip().lower()
        == "requested_relation_bundle"
        and bool(slot.get("source_passage_bundle"))
    ]
    authoritative_relation_coverage = set().union(
        *(
            _paper_guide_source_relation_anchors(
                str(slot.get("evidence_quote") or slot.get("evidenceQuote") or "")
            )
            for slot in authoritative_relation_slots
        )
    ) if authoritative_relation_slots else set()
    if (
        requested_relations
        and requested_relations.issubset(authoritative_relation_coverage)
    ):
        # Scanner cards are useful when the initial plan is incomplete, but
        # replacing this exact bundle with several broad anchored excerpts
        # creates duplicate visible cards and can lose a figure locator.
        return plan
    budget = dict(plan.get("budget") or {}) if isinstance(plan.get("budget"), dict) else {}
    try:
        limit = max(0, int(budget.get("system_a") or 0))
    except (TypeError, ValueError):
        limit = 0
    if limit < 2:
        return plan

    hits = [dict(hit) for hit in list(answer_hits or []) if isinstance(hit, dict)]
    promoted: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    late_evidence = [
        dict(item)
        for item in [*list(evidence_cards or []), *list(support_slots or [])]
        if isinstance(item, dict)
    ]
    prompt_terms = (
        evidence_alignment_tokens(str(prompt or ""))
        | set(_paper_guide_semantic_query_terms(str(prompt or "")))
    )

    def _late_evidence_rank(raw_card: dict) -> tuple[int, int, int]:
        primary = (
            dict(raw_card.get("primary_evidence") or {})
            if isinstance(raw_card.get("primary_evidence"), dict)
            else {}
        )
        quote = str(
            primary.get("snippet")
            or primary.get("evidence_quote")
            or raw_card.get("snippet")
            or raw_card.get("evidence_quote")
            or raw_card.get("locate_anchor")
            or raw_card.get("evidence_atom_text")
            or raw_card.get("cue")
            or ""
        ).strip()
        overlap = len(prompt_terms & evidence_alignment_tokens(quote))
        anchored = int(
            bool(
                primary.get("block_id")
                or primary.get("anchor_id")
                or raw_card.get("block_id")
                or raw_card.get("anchor_id")
            )
        )
        return overlap, anchored, -len(quote)

    late_evidence.sort(key=_late_evidence_rank, reverse=True)
    for raw_card in late_evidence:
        if not isinstance(raw_card, dict):
            continue
        primary = (
            dict(raw_card.get("primary_evidence") or {})
            if isinstance(raw_card.get("primary_evidence"), dict)
            else {}
        )
        primary = bind_source_passage_primary(raw_card, primary, hits)
        source_path = str(
            primary.get("source_path") or raw_card.get("source_path") or ""
        ).strip()
        evidence_quote = str(
            primary.get("snippet")
            or primary.get("evidence_quote")
            or raw_card.get("snippet")
            or raw_card.get("evidence_quote")
            or raw_card.get("locate_anchor")
            or raw_card.get("evidence_atom_text")
            or raw_card.get("cue")
            or ""
        ).strip()
        block_id = str(primary.get("block_id") or raw_card.get("block_id") or "").strip()
        anchor_id = str(primary.get("anchor_id") or raw_card.get("anchor_id") or "").strip()
        heading_path = str(
            primary.get("heading_path")
            or raw_card.get("heading_path")
            or raw_card.get("heading")
            or ""
        ).strip()
        if not source_path or len(evidence_quote) < 40 or not (block_id or anchor_id):
            continue
        identity = (
            source_path.replace("\\", "/").lower(),
            block_id or anchor_id,
            re.sub(r"\s+", " ", evidence_quote[:180]).lower(),
        )
        if identity in seen:
            continue
        card_keys = _citation_plan_source_keys(
            {"source_path": source_path, "source_name": raw_card.get("source_name")}
        )
        candidate_hits = [
            index
            for index, hit in enumerate(hits, start=1)
            if card_keys.intersection(_citation_plan_source_keys(hit))
        ]
        if not candidate_hits:
            continue
        seen.add(identity)
        promoted.append(
            {
                "claim_type": str(raw_card.get("claim_type") or "paper_evidence").strip(),
                "preferred_system": "system_a",
                "topic": heading_path or str(raw_card.get("source_name") or "retrieved evidence"),
                "candidate_hits": [candidate_hits[0]],
                "support_example": str(raw_card.get("support_example") or "").strip(),
                "source_path": source_path,
                "source_name": str(
                    primary.get("source_name") or raw_card.get("source_name") or ""
                ).strip(),
                "heading_path": heading_path,
                "evidence_quote": evidence_quote,
                "evidence_selection_reason": "late_source_scan_evidence",
                "block_id": block_id,
                "anchor_id": anchor_id,
                "anchor_kind": str(
                    primary.get("anchor_kind") or raw_card.get("anchor_kind") or ""
                ).strip(),
                "page_start": int(
                    primary.get("page_start")
                    or primary.get("pageStart")
                    or raw_card.get("page_start")
                    or 0
                ),
                "page_end": int(
                    primary.get("page_end")
                    or primary.get("pageEnd")
                    or raw_card.get("page_end")
                    or primary.get("page_start")
                    or raw_card.get("page_start")
                    or 0
                ),
                "strict_locate": True,
                "candidate_refs": [],
                "instruction": "Use this for the matching factual facet from the retrieved paper text.",
            }
        )
        if len(promoted) >= limit:
            break
    if len(promoted) < 2:
        return plan

    existing_system_a = [
        dict(slot)
        for slot in list(plan.get("slots") or [])
        if isinstance(slot, dict)
        and str(slot.get("preferred_system") or "system_a").strip().lower() == "system_a"
    ]
    existing_coverage = max(
        (
            len(
                prompt_terms
                & evidence_alignment_tokens(
                    str(slot.get("evidence_quote") or slot.get("evidenceQuote") or "")
                )
            )
            for slot in existing_system_a
        ),
        default=0,
    )
    promoted_coverage = max(
        (
            len(prompt_terms & evidence_alignment_tokens(str(slot.get("evidence_quote") or "")))
            for slot in promoted
        ),
        default=0,
    )
    if existing_coverage >= max(4, promoted_coverage):
        # A source-aligned plan may be unanchored only because it was rebuilt
        # from the immutable Markdown after the first block scan.  Do not let
        # two earlier, block-bound but less relevant cards displace it.
        return plan

    system_b_slots = [
        dict(slot)
        for slot in list(plan.get("slots") or [])
        if isinstance(slot, dict)
        and str(slot.get("preferred_system") or "").strip().lower() == "system_b"
    ]
    plan["slots"] = promoted + system_b_slots
    per_paragraph = (
        dict(plan.get("per_paragraph_budget") or {})
        if isinstance(plan.get("per_paragraph_budget"), dict)
        else {}
    )
    per_paragraph["system_a"] = max(
        int(per_paragraph.get("system_a") or 0), len(promoted)
    )
    plan["per_paragraph_budget"] = per_paragraph
    plan["system_a_enabled"] = True
    plan["late_evidence_refresh"] = True
    return attach_direct_source_evidence(plan, answer_hits)


def _planned_binder_table_cells(line: str) -> list[tuple[int, int, str]]:
    """Return non-empty Markdown table cell spans without rebuilding the row."""

    pipe_positions = [
        match.start()
        for match in re.finditer(r"(?<!\\)\|", str(line or ""))
    ]
    if len(pipe_positions) < 2:
        return []
    boundaries = [-1, *pipe_positions, len(line)]
    cells: list[tuple[int, int, str]] = []
    for left, right in zip(boundaries, boundaries[1:]):
        raw_start = left + 1
        raw_end = right
        raw_cell = line[raw_start:raw_end]
        if not raw_cell.strip():
            continue
        leading = len(raw_cell) - len(raw_cell.lstrip())
        trailing = len(raw_cell) - len(raw_cell.rstrip())
        start = raw_start + leading
        end = raw_end - trailing if trailing else raw_end
        cells.append((start, end, line[start:end]))
    return cells
