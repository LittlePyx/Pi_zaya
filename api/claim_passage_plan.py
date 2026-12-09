from __future__ import annotations

import re
from pathlib import Path

from api.citation_display_registry import _canonical_source_path_identity, _citation_claim_context
from kb.citation_marker_context import numeric_marker_is_content
from kb.citation_sentences import citation_sentence_spans
from kb.citation_table_context import cited_table_cell_claims
from kb.claim_evidence_runtime import _claim_units, _support_score
from kb.evidence_binding import assess_system_a_hit_binding
from kb.evidence_term_mapping import evidence_alignment_tokens, specific_method_identities
from kb.source_blocks import load_source_blocks_cached, normalize_match_text
from kb.source_passage_evidence import claim_passage_concepts_covered
from kb.claim_source_scope import explicit_owned_comparison_clause, owned_source_body_claim
from kb.explicit_source_attribution import source_attribution_covered, section_location_covered
from kb.provided_premises import supplied_passage_prefix
from kb.theory_evidence import _verified_display_formula_origin
from kb.quoted_source_detail import quoted_detail_context,literal_detail_candidates
from api.declared_training_role import retain_declared_training_role,retain_declared_unpaired_observations


def message_citation_plan(rec: dict | None) -> dict:
    if not isinstance(rec, dict):
        return {}
    meta = dict(rec.get("meta") or {}) if isinstance(rec.get("meta"), dict) else {}
    answer_quality = dict(meta.get("answer_quality") or {}) if isinstance(meta.get("answer_quality"), dict) else {}
    plan = answer_quality.get("citation_plan")
    if isinstance(plan, dict) and plan:
        return dict(plan)
    contracts = dict(meta.get("paper_guide_contracts") or {}) if isinstance(meta.get("paper_guide_contracts"), dict) else {}
    plan = contracts.get("citation_plan")
    return dict(plan) if isinstance(plan, dict) and plan else {}


def _supports(claim: str, quote: str, heading: str, source: str, *, binding_meta: dict | None = None) -> bool:
    claim = explicit_owned_comparison_clause(claim, source)
    if not section_location_covered(claim, heading):
        return False
    # Related summary-statistic prose cannot substitute for a target theorem.
    if not source_attribution_covered(claim, quote, source):
        return False
    if not claim_passage_concepts_covered(claim, quote):
        return False
    if _support_score(claim, f"{quote}\n{heading}\n{source}") < 5:
        return False
    if specific_method_identities(claim) & specific_method_identities(quote):
        def requirements(text):
            facts = []
            for match in re.finditer(r"\b(?:requires?|needs?)\s+([^.;\n]+)", text, re.I):
                negative = bool(re.search(r"\b(?:not|never)\s*$", text[:match.start()], re.I))
                facts.append((not negative, evidence_alignment_tokens(match[1])))
            for match in re.finditer(r"\bneither\s+(.+?)\s+nor\s+(.+?)\s+(?:is|are)\s+(?:needed|required|necessary)", text, re.I):
                facts.append((False, evidence_alignment_tokens(match[1] + " " + match[2])))
            return facts
        if any(a != b and len(x & y) >= 2 for a,x in requirements(claim) for b,y in requirements(quote)):
            return False
    binding = assess_system_a_hit_binding(
        answer_claim=claim, hit={"text": quote},
        meta={**(binding_meta or {}), "citation_plan_evidence_authoritative": True, "citation_plan_full_evidence_quote": quote},
        heading=heading, evidence_quote=quote, source_name=source,
    )
    return not binding.get("suppress_link", True)


def _verified_passage(passage: dict, source: str) -> dict:
    """Check the retrieved passage's text and complete locator against its own source."""
    quote = str(passage.get("text") or "").strip()
    if passage.get("source_path") and _canonical_source_path_identity(str(passage["source_path"])) != _canonical_source_path_identity(source):
        return {}
    if len(quote) < 40 or not passage.get("block_id") or not passage.get("page_start"):
        return {}
    path = Path(source)
    if not path.is_file():
        from api.reference_ui import _resolve_source_md_path
        path = _resolve_source_md_path(source)
    if path is None:
        return {}
    for block in load_source_blocks_cached(path):
        if str(block.get("block_id") or "") != str(passage["block_id"]):
            continue
        if any(str(block.get(key) or "") != str(passage.get(key) or "")
               for key in ("anchor_id", "page_start", "page_end", "heading_path")):
            return {}
        if normalize_match_text(quote) not in normalize_match_text(str(block.get("text") or "")):
            return {}
        return {**passage, "text": quote, "anchor_kind": str(block.get("kind") or "paragraph"),
                "source_block_text": str(block.get("text") or "")}
    return {}


def _slot_supports(claim: str, slot: dict) -> bool:
    passage = _verified_passage({**slot, "text": slot.get("evidence_quote")}, str(slot.get("source_path") or ""))
    if slot.get("block_id") and not passage:
        return False
    if slot.get("evidence_selection_reason") == "claim_source_passage":
        return bool(passage) and _passage_supports(claim, passage, str(slot.get("source_name") or ""),source_path=str(slot.get('source_path') or ''))
    quote = passage["text"] if passage else str(slot.get("evidence_quote") or "")
    if passage and _support_score(owned_source_body_claim(claim, str(slot.get('source_name') or slot.get('source_path') or '')), quote) < 5:
        return False
    proof = {}
    if passage and slot.get('evidence_selection_reason') in {'prompt_contract_block', 'prompt_aligned_source_sentence'}:
        proof = {'citation_plan_evidence_selection_reason': slot['evidence_selection_reason'],
                 'primary_block_id': passage['block_id'], 'primary_anchor_id': passage['anchor_id'],
                 'page_start': passage['page_start']}
    return _supports(claim, quote, str(slot.get("heading_path") or ""), str(slot.get("source_name") or ""), binding_meta=proof)


def _literal_verified_passage(passage: dict, source: str) -> dict:
    verified = _verified_passage(passage, source)
    if not verified:
        return {}
    try:
        block = next(b for b in load_source_blocks_cached(Path(source)) if b['block_id']==verified['block_id'])
    except (OSError, ValueError, StopIteration):
        return {}
    raw = str(block.get('raw_text') or '')
    flat = lambda value: re.sub(r'\s+','',value)
    return {**verified, 'literal_block_text':raw} if flat(verified['text']) in flat(raw) else {}


def with_verified_slot_origin(detail: dict, slot: dict) -> dict:
    """Preserve existing selection provenance across a verified quote overlay."""
    reason = slot.get('evidence_selection_reason')
    if reason not in {'prompt_contract_block', 'prompt_aligned_source_sentence'}:
        return detail
    source = str(slot.get('source_path') or '')
    if _canonical_source_path_identity(source) != _canonical_source_path_identity(str(detail.get('source_path') or '')):
        return detail
    planned = _literal_verified_passage({**slot, 'text': slot.get('evidence_quote')}, source)
    displayed = _literal_verified_passage({**detail, 'text': detail.get('evidence_quote')}, source)
    if not planned or not displayed or any(planned.get(k) != displayed.get(k) for k in ('block_id','anchor_id','heading_path','page_start','page_end')):
        return detail
    a, b = (normalize_match_text(p['text']) for p in (planned, displayed))
    if a not in b and b not in a:
        return detail
    return {**detail, 'citation_plan_evidence_selection_reason': reason}


def keep_verified_occurrence_excerpt(detail: dict, slots: list[dict]) -> dict | None:
    """Keep this occurrence's verified block through lossy card compaction.

    Restore only a supplied, literal span of the very same physical block when
    the compact preview lost a premise. All ordinary support gates still run.
    """
    if detail.get('is_inpaper') or detail.get('citation_route')!='system_a' or detail.get('evidence_source')!='verified_source_excerpt':
        return None
    source=str(detail.get('source_path') or '')
    current=_literal_verified_passage({**detail,'text':detail.get('evidence_quote')},source)
    claim=str(detail.get('answer_claim') or '')
    if not current or not claim:
        return None
    from api.citation_occurrence_support import verified_occurrence_candidates
    for slot in slots:
        if _canonical_source_path_identity(str(slot.get('source_path') or ''))!=_canonical_source_path_identity(source):
            continue
        planned=_literal_verified_passage({**slot,'text':slot.get('evidence_quote')},source)
        if not planned or any(planned.get(k)!=current.get(k) for k in ('block_id','anchor_id','heading_path','page_start','page_end')):
            continue
        if verified_occurrence_candidates(detail,[detail],claim):
            return dict(detail)
        quotes=[planned['text']]
        if detail.get('reader_evidence_source') in {'verified_source_block','citation_plan_located_block'}:
            quotes.append(str(detail.get('reader_evidence_quote') or ''))
        for quote in dict.fromkeys(quotes):
            if not 40<=len(quote)<=1800:
                continue
            restored={**detail, **{key:quote for key in ('evidence_quote','card_evidence','raw','summary_line')},
                      'source_excerpt_previous_quote':detail.get('evidence_quote')}
            if _literal_verified_passage({**restored,'text':quote},source) and verified_occurrence_candidates(restored,[restored],claim):
                return restored
    return None


def _declared_source_passages(slot: dict) -> list[dict]:
    """Complete omitted fields on explicitly retrieved, identified passages.

    Revalidate the parent and the child's text, block, anchor and declared page;
    never replace conflicting fields or search for a different occurrence.
    """
    source = str(slot.get("source_path") or "")
    if slot.get("source_passage_bundle") is not True or not _verified_passage(
        {**slot, "text": slot.get("evidence_quote")}, source
    ):
        return []
    path = Path(source)
    if not path.is_file():
        from api.reference_ui import _resolve_source_md_path
        path = _resolve_source_md_path(source)
    if path is None:
        return []
    blocks = {str(b["block_id"]): b for b in load_source_blocks_cached(path)}
    result = []
    for raw in slot.get("direct_source_evidence") or []:
        if not isinstance(raw, dict) or not all(raw.get(k) for k in ("block_id", "anchor_id", "page_start")):
            continue
        block = blocks.get(str(raw["block_id"]))
        if not block:
            continue
        completed = {**{k: block[k] for k in ("heading_path", "page_end")}, **raw}
        passage = _verified_passage(completed, source)
        if passage:
            result.append(passage)
    return result


def _retrieved_passages(slots: list[dict], hits: list[dict], source: str) -> dict[str, dict]:
    identity = _canonical_source_path_identity(source)
    result = {}
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        meta = hit.get("meta") or {}
        if _canonical_source_path_identity(str(meta.get("source_path") or "")) != identity:
            continue
        for raw in meta.get("source_passages") or []:
            if isinstance(raw, dict) and (passage := _verified_passage(supplied_passage_prefix(raw), source)):
                result[str(passage["block_id"])] = passage
    for slot in slots:
        for passage in _declared_source_passages(slot):
            result[str(passage["block_id"])] = passage
    return result


def _passage_slot(parent: dict, passage: dict, number: int) -> dict:
    return {
        "claim_type": "paper_evidence", "preferred_system": "system_a",
        "source_path": parent["source_path"], "source_name": parent.get("source_name", ""),
        "candidate_hits": [number], "evidence_quote": passage["text"],
        "citation_plan_full_evidence_quote": passage["source_block_text"],
        **{key: passage.get(key) for key in ("heading_path", "page_start", "page_end", "block_id", "anchor_id")},
        "anchor_kind": passage["anchor_kind"], "strict_locate": True,
        "source_passage_bundle": True, "evidence_selection_reason": "claim_source_passage",
    }


def _passage_supports(claim: str, passage: dict, source_name: str, *, source_path: str='') -> bool:
    # Keep source ownership checks while requiring the body to meet the
    # existing score independently of titles and section headings.
    text = passage["text"]
    # A paragraph may name compared methods but refer to its own method as
    # "we". Remove only the exact owning paper's name from the body-only check;
    # all remaining actions, objects and other method names still pass both
    # body support and binding gates without help from the heading.
    body_claim = owned_source_body_claim(claim, source_name)
    proof=_verified_display_formula_origin(body_claim,passage,source_path or str(passage.get('source_path') or ''))
    verified=_verified_passage(passage,source_path) if source_path else {}
    return _support_score(body_claim, text) >= 5 and _supports(body_claim, text, str(verified.get('heading_path') or ''), source_name,binding_meta=proof)


def _deduplicate_verified_slots(slots: list[dict]) -> list[dict]:
    """Repeated identical physical evidence is one passage, not ambiguity."""
    result = []
    seen = {}
    for slot in slots:
        source = str(slot.get('source_path') or '')
        passage = _verified_passage({**slot, 'text': slot.get('evidence_quote')}, source)
        key = (_canonical_source_path_identity(source), *(str(slot.get(k) or '') for k in
               ('block_id','anchor_id','heading_path','page_start','page_end','evidence_quote','evidence_selection_reason')),
               str(slot.get('preferred_system') or 'system_a'), tuple(slot.get('candidate_hits') or []))
        previous = seen.get(key) if passage else None
        same_children = previous is not None and all(previous.get(k) == slot.get(k) for k in ('direct_source_evidence','source_passage_bundle'))
        claims = list(dict.fromkeys([*(previous or {}).get('passage_bound_claims', []), *slot.get('passage_bound_claims', [])]))
        if same_children and all(_slot_supports(c, previous) for c in claims):
            if claims:
                previous['passage_bound_claims'] = claims
            continue
        result.append(slot)
        if passage:
            seen[key] = slot
    return result


def prepare_claim_passage_plan(rec: dict, ref_pack: dict | None, answer: str) -> dict:
    """Add only retrieved, verified same-source passages needed by cited claims.

    Keep document numbers stable. The renderer can then give each passage its
    own anchor/card instead of using one source-level quote for every sentence.
    """
    plan = message_citation_plan(rec)
    slots = [dict(slot) for slot in plan.get("slots", []) if isinstance(slot, dict)]
    if not slots or not isinstance(ref_pack, dict):
        return rec
    canonical = list((rec.get("meta") or {}).get("canonical_hit_paths") or [])
    hits = [hit for hit in ref_pack.get("hits", []) if isinstance(hit, dict)]
    valid_slots = [slot for slot in slots if not slot.get("passage_bound_claims") or _verified_passage(
        {**slot, "text": slot.get("evidence_quote")}, str(slot.get("source_path") or ""))]
    valid_slots = _deduplicate_verified_slots(valid_slots)
    added = len(valid_slots) != len(slots)
    slots = valid_slots
    # Older render plans may have created a full-block fallback beside the
    # original excerpt of that same verified block. Reuse the original slot,
    # rechecking every inherited claim; do not let two views compete again.
    for slot in list(slots):
        if slot.get("evidence_selection_reason") != "claim_source_passage":
            continue
        primary = next((s for s in slots if s is not slot
                        and s.get("evidence_selection_reason") != "claim_source_passage"
                        and s.get("block_id") == slot.get("block_id")
                        and _canonical_source_path_identity(str(s.get("source_path") or "")) == _canonical_source_path_identity(str(slot.get("source_path") or ""))
                        and _verified_passage({**s, "text": s.get("evidence_quote")}, str(s.get("source_path") or ""))), None)
        if primary is not None:
            claims = [c for c in slot.get("passage_bound_claims", []) if _slot_supports(c, primary)]
            if len(claims) != len(slot.get('passage_bound_claims', [])):
                if len(str(slot.get('evidence_quote') or '')) > 1800 or not all(_slot_supports(c, slot) for c in primary.get('passage_bound_claims', [])):
                    continue
                primary['passage_quote_previous'] = primary.get('evidence_quote')
                primary['evidence_quote'] = slot['evidence_quote']
                claims = list(slot.get('passage_bound_claims', []))
            primary["passage_bound_claims"] = list(dict.fromkeys([*primary.get("passage_bound_claims", []), *claims]))
            slots.remove(slot)
            added = True
    for slot in slots:
        passage = _verified_passage({**slot, "text": slot.get("evidence_quote")}, str(slot.get("source_path") or ""))
        full = passage.get("source_block_text") if passage else None
        if full and slot.get("citation_plan_full_evidence_quote") != full:
            slot["citation_plan_full_evidence_quote"] = full
            added = True
        elif not full and slot.pop("citation_plan_full_evidence_quote", None) is not None:
            added = True
    units=[*_claim_units(answer), *cited_table_cell_claims(answer)]
    for marker in re.finditer(r'(?<!\[)\[(\d{1,4})\](?!\])',answer):
        if not numeric_marker_is_content(answer,marker.start()):
            context=_citation_claim_context(answer,marker.start(),marker.end())
            if context.startswith('$$') and context.endswith('$$'):
                units.append(context+f'\n\n原文等式 / Source equation [{marker[1]}].')
            elif quoted_detail_context(answer,marker.start(),marker.end()):
                units.append(context)
    for claim in units:
        for marker in re.finditer(r"(?<!\[)\[(\d{1,4})\](?!\])", claim):
            if numeric_marker_is_content(claim, marker.start()):
                continue
            local_claim = _citation_claim_context(claim, marker.start(), marker.end())
            number = int(marker[1])
            if not 0 < number <= len(canonical):
                continue
            identity = _canonical_source_path_identity(str(canonical[number - 1]))
            source_slots = [slot for slot in slots
                            if str(slot.get("preferred_system") or "system_a").lower() == "system_a"
                            and _canonical_source_path_identity(str(slot.get("source_path") or "")) == identity]
            if not source_slots:
                continue
            supported_slots = [slot for slot in source_slots if _slot_supports(local_claim, slot)]
            excerpt_slots = [slot for slot in supported_slots if _support_score(local_claim, str(slot.get("evidence_quote") or "")) >= 5 and _supports(
                local_claim, str(slot.get("evidence_quote") or ""),
                str(slot.get("heading_path") or ""), str(slot.get("source_name") or ""))]
            if len(excerpt_slots) == 1:
                supported_slots = excerpt_slots
            if supported_slots:
                unique_verified = (
                    len(supported_slots) == 1
                    and bool(_verified_passage(
                        {**supported_slots[0], "text": supported_slots[0].get("evidence_quote")},
                        str(supported_slots[0].get("source_path") or ""),
                    ))
                )
                if len(supported_slots) == 1 and (unique_verified or supported_slots[0].get("passage_bound_claims")):
                    slot = supported_slots[0]
                    claims = list(slot.get("passage_bound_claims") or [])
                    if local_claim not in claims:
                        slot["passage_bound_claims"] = [*claims, local_claim]
                        added = True
                continue
            # A related heading cannot make an unrelated body support a claim.
            candidates = {key: passage for key, passage in _retrieved_passages(
                source_slots, hits, str(source_slots[0]["source_path"])
            ).items() if _passage_supports(local_claim, passage, str(source_slots[0].get("source_name") or ""),source_path=str(source_slots[0]['source_path']))}
            candidates=literal_detail_candidates(local_claim,candidates)
            if not candidates:
                for slot in source_slots:
                    parent = _verified_passage({**slot, 'text': slot.get('evidence_quote')}, str(slot.get('source_path') or ''))
                    if parent and 40 <= len(parent['source_block_text']) <= 1800:
                        full = {**parent, 'text': parent['source_block_text']}
                        if _passage_supports(local_claim, full, str(slot.get('source_name') or ''),source_path=str(slot['source_path'])):
                            candidates[str(full['block_id'])] = full
            # Multiple physically different matches are ambiguous; never pick
            # a page by retrieval order or turn a namesake paper into evidence.
            if len(candidates) != 1:
                continue
            passage = next(iter(candidates.values()))
            primary = next((s for s in source_slots if s.get('block_id') == passage.get('block_id') and s.get('anchor_id') == passage.get('anchor_id')), None)
            if primary is not None and all(_passage_supports(c, passage, str(primary.get('source_name') or '')) for c in primary.get('passage_bound_claims', [])):
                primary['passage_quote_previous'] = primary.get('evidence_quote')
                primary['evidence_quote'] = passage['text']
                primary['evidence_selection_reason'] = 'claim_source_passage'
                primary['passage_bound_claims'] = list(dict.fromkeys([*primary.get('passage_bound_claims', []), local_claim]))
                added = True
                continue
            slots.append({**_passage_slot(source_slots[0], passage, number), "passage_bound_claims": [local_claim]})
            added = True
    if not added:
        return rec
    result = dict(rec)
    meta = dict(rec.get("meta") or {})
    expanded = {**plan, "slots": slots}
    for key in ("answer_quality", "paper_guide_contracts"):
        meta[key] = {**dict(meta.get(key) or {}), "citation_plan": expanded}
    result["meta"] = meta
    return result


def prepare_claim_passage_render(rec: dict, ref_pack: dict | None, answer: str) -> tuple[dict, str]:
    """Give an uncited sentence its own verified passage within a cited paragraph.

    Only distribute one existing paragraph-end document coordinate, including
    its repeated markers earlier in the paragraph. Do not
    infer a source for mixed-source, uncited, mathematical or code paragraphs.
    Raw generation and retrieved evidence remain unchanged.
    """
    if not isinstance(ref_pack, dict):
        return rec, answer
    from kb.loss_identity_scope import prune_unverified_scope_assertions
    answer=prune_unverified_scope_assertions(answer,message_citation_plan(rec))
    answer=retain_declared_training_role(rec,ref_pack,answer)
    answer=retain_declared_unpaired_observations(rec,ref_pack,answer)
    canonical = list((rec.get("meta") or {}).get("canonical_hit_paths") or [])
    slots = [dict(s) for s in message_citation_plan(rec).get("slots", []) if isinstance(s, dict)]
    insertions = []
    in_fence = False
    for paragraph in re.finditer(r'[^\n]+', answer):
        text = paragraph[0]
        if text.strip().startswith(('```', '~~~', '$$')):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        markers = [m for m in re.finditer(r'(?<!\[)\[(\d{1,4})\](?!\])', text)
                   if not numeric_marker_is_content(text, m.start())]
        if not markers or len({int(m[1]) for m in markers}) != 1 or not re.fullmatch(r'[\s.!?。！？]*', text[markers[-1].end():]):
            continue
        number = int(markers[0][1])
        if not 0 < number <= len(canonical):
            continue
        source = str(canonical[number-1])
        verified = []
        source_slots = []
        for slot in slots:
            if str(slot.get('preferred_system') or 'system_a').lower() != 'system_a':
                continue
            if _canonical_source_path_identity(str(slot.get('source_path') or '')) != _canonical_source_path_identity(source):
                continue
            source_slots.append(slot)
            passage = _verified_passage({**slot, 'text': slot.get('evidence_quote')}, source)
            if passage:
                verified.append((slot, passage))
        if source_slots:
            existing = {p['block_id'] for _, p in verified}
            # Distribution requires the existing plan's declared children.
            # A raw retrieval hit cannot revive a missing/stale planned slot.
            for block_id, passage in _retrieved_passages(source_slots, [], source).items():
                if block_id not in existing:
                    verified.append((_passage_slot(source_slots[0], passage, number), passage))
        if len({p['block_id'] for _, p in verified}) < 2:
            continue
        cited_blocks = set()
        primary_blocks = {slot.get('block_id') for slot in source_slots
                          if slot.get('evidence_selection_reason') != 'claim_source_passage'}
        if len(markers) > 1:
            for marker in markers:
                cited_claim = _citation_claim_context(text, marker.start(), marker.end())
                supported = {p['block_id'] for slot, p in verified if _slot_supports(cited_claim, slot)}
                if len(supported) == 1:
                    cited_blocks.update(supported)
        for start, end in citation_sentence_spans(text):
            claim = text[start:end].strip()
            if any(start <= marker.start() < end for marker in markers) or len(claim) < 20:
                continue
            losses = set(re.findall(r'\bL\s*(\d+)\b', claim, re.I))
            matches = [(slot, p) for slot, p in verified
                       if losses <= set(re.findall(r'\bL\s*(\d+)\b', p['source_block_text'], re.I))
                       and _slot_supports(claim, slot)]
            if not matches:
                full_matches = [(slot, {**p, 'text': p['source_block_text']}) for slot, p in verified
                                if 40 <= len(p['source_block_text']) <= 1800
                                and losses <= set(re.findall(r'\bL\s*(\d+)\b', p['source_block_text'], re.I))
                                and _passage_supports(claim, {**p, 'text': p['source_block_text']}, str(slot.get('source_name') or ''),source_path=str(slot['source_path']))
                                and all(_slot_supports(c, {**slot, 'evidence_quote': p['source_block_text']}) for c in slot.get('passage_bound_claims', []))]
                if len({p['block_id'] for _, p in full_matches}) == 1:
                    slot, p = full_matches[0]
                    slot['passage_quote_previous'] = slot.get('evidence_quote')
                    slot['evidence_quote'] = p['text']
                    slot['evidence_selection_reason'] = 'claim_source_passage'
                    matches = [(slot, p)]
            if len({p['block_id'] for _, p in matches}) != 1:
                continue
            slot, passage = matches[0]
            # Repeated coordinates already cover the primary excerpt. Add a
            # marker only to expose a separately located supporting passage.
            if passage['block_id'] in cited_blocks or (len(markers) > 1 and passage['block_id'] in primary_blocks):
                continue
            if not any(s is slot for s in slots):
                slots.append(slot)
            # Binding stores the precise sentence, not the whole paragraph.
            slot['passage_bound_claims'] = list(dict.fromkeys([*slot.get('passage_bound_claims', []), claim]))
            insertions.append((paragraph.start()+end, f' [{number}]'))
    if insertions:
        for position, marker in reversed(insertions):
            answer = answer[:position]+marker+answer[position:]
        rec = {**rec, 'meta': dict(rec.get('meta') or {})}
        plan = {**message_citation_plan(rec), 'slots': slots}
        for key in ('answer_quality', 'paper_guide_contracts'):
            rec['meta'][key] = {**dict(rec['meta'].get(key) or {}), 'citation_plan': plan}
    return prepare_claim_passage_plan(rec, ref_pack, answer), answer
