from __future__ import annotations

import re

from api.claim_passage_plan import _supports, _verified_passage
from kb.theory_evidence import _verified_display_formula_origin
from kb.claim_evidence_runtime import _support_score
from kb.claim_source_scope import owned_source_body_claim


def verified_occurrence_candidates(current: dict, candidates: list[dict], claim: str) -> list[dict] | None:
    """Recheck each occurrence against its displayed, physically verified quote.

    Legacy metadata-only cards retain their existing path. A source-verified
    card cannot authorize later claims merely because its first claim passed.
    """
    if current.get("evidence_source") != "verified_source_excerpt":
        return None
    result = []
    for row in candidates:
        source = str(row.get("source_path") or "")
        passage = _verified_passage({**row, "text": row.get("evidence_quote")}, source)
        if not passage or _support_score(owned_source_body_claim(claim, str(row.get('source_name') or source)), passage['text']) < 5:
            continue
        proof = {}
        reason = row.get('citation_plan_evidence_selection_reason') or row.get('selection_reason')
        if row.get('citation_plan_slot') and reason in {'prompt_contract_block', 'prompt_aligned_source_sentence'}:
            proof = {'citation_plan_evidence_selection_reason': reason,
                     'primary_block_id': passage['block_id'], 'primary_anchor_id': passage['anchor_id'],
                     'page_start': passage['page_start']}
        if not proof:
            proof=_verified_display_formula_origin(claim,passage,source)
        if _supports(claim, passage["text"], str(passage.get("heading_path") or ""), str(row.get("source_name") or ""), binding_meta=proof):
            result.append(row)
    return result


def _incidental_occurrence_label(claim: str) -> bool:
    if not claim.rstrip().endswith((':', '：')):
        return False
    # A full assertion can introduce an equation with a colon. A topic label
    # has no predicate and must not become the card's representative claim.
    predicate = (r'\b(?:is|are|was|were|states?|defines?|shows?|equals?|splits?|'
                 r'satisf(?:y|ies)|assum(?:es?|ing)|requires?|uses?|trains?|predicts?)\s+(?![:：])\S'
                 r'|(?:表示|定义为|写作|写为|等于|分为|分成|划分为|表明|指出|说明|假设)(?=[^\s:：])')
    return not re.search(predicate, claim, re.I)


def refresh_verified_occurrence_claims(markdown: str, rows: list[dict]) -> list[dict]:
    from api.citation_display_registry import _ANSWER_CITATION_LINK_RE, _citation_claim_context

    claims: dict[str, list[str]] = {}
    for match in _ANSWER_CITATION_LINK_RE.finditer(markdown):
        claims.setdefault(match[2], []).append(_citation_claim_context(markdown, match.start(), match.end()))
    result = []
    for row in rows:
        if row.get("evidence_source") != "verified_source_excerpt":
            result.append(row)
            continue
        actual = claims.get(str(row.get("anchor") or ""), [])
        # A label or an unsupported early occurrence is not the claim of a
        # later, correctly supported passage. Card compaction can erase such
        # a label and let a same-paper cache overlay select another block.
        supported = next((claim for claim in actual
                          if not _incidental_occurrence_label(claim)
                          and verified_occurrence_candidates(row, [row], claim)), None)
        if supported:
            result.append({**row, "answer_claim": supported})
    return result


def expand_verified_occurrence_quotes(markdown: str, rows: list[dict], link_pattern, claim_context) -> list[dict]:
    """Use the actual located block when a preview omits a supported clause.

    Keep existing excerpts and add a claim-scoped candidate only for missing
    support. The same 1800-character literal/physical bounds still apply.
    """
    from kb.citation_marker_context import numeric_marker_is_content
    from kb.source_excerpt import scoped_source_blocks
    from api.source_card_contract import refresh_source_citation_cards
    from api.citation_display_registry import system_a_source_key
    from hashlib import sha256

    claims={}
    sources={str(row.get('anchor') or ''): system_a_source_key(row) for row in rows}
    for m in link_pattern.finditer(markdown):
        source=sources.get(m[2])
        if source and not numeric_marker_is_content(markdown,m.start()):
            claims.setdefault(source,[]).append(claim_context(markdown,m.start(),m.end()))
    result=[]
    covered={source: {i for i,c in enumerate(units)
                     if any(system_a_source_key(r)==source and verified_occurrence_candidates(r,[r],c) for r in rows)}
             for source,units in claims.items()}
    for row in rows:
        # Compaction can assign an occurrence to another block of this paper.
        # Consider its claims before rebinding, while expanding only this
        # already verified block and preserving every old supported claim.
        units=claims.get(system_a_source_key(row),[])
        current=_verified_passage({**row,'text':row.get('evidence_quote')},str(row.get('source_path') or '')) if units and row.get('evidence_source')=='verified_source_excerpt' else {}
        blocks=scoped_source_blocks(row) if current else []
        if len(blocks)!=1:
            result.append(row);continue
        raw=str(blocks[0].get('raw_text') or '').strip()
        quote=str(row.get('evidence_quote') or '').strip()
        if not 40<=len(raw)<=1800 or raw==quote or re.sub(r'\s+','',quote) not in re.sub(r'\s+','',raw):
            result.append(row);continue
        def supported(detail):
            return {i for i,c in enumerate(units) if verified_occurrence_candidates(detail,[detail],c)}
        before=supported(row)
        candidate=refresh_source_citation_cards([{**row,'evidence_quote':raw,'card_evidence':raw,'raw':raw,'summary_line':raw}],render_locale=str(row.get('render_locale') or ''))[0]
        after=supported(candidate)
        missing=after-covered[system_a_source_key(row)]
        if before<after and missing:
            identity=system_a_source_key(row)+'\n'+str(row.get('block_id') or '')+'\n'+raw
            anchor='kb-cite-'+sha256(identity.encode('utf8')).hexdigest()[:10]+'-'+str(row.get('num') or 1)
            replace_unusable=anchor==row.get('anchor') and not before
            existing={str(r.get('anchor') or '') for r in [*rows,*result]}
            while anchor in existing and not replace_unusable:
                anchor='kb-cite-'+sha256((identity+'\n'+anchor).encode('utf8')).hexdigest()[:10]+'-'+str(row.get('num') or 1)
            candidate={**candidate,'anchor':anchor,'occurrence_preview_anchor':str(row.get('anchor') or ''),
                       'passage_bound_claims':[units[i] for i in sorted(missing)]}
            result.append(candidate)
            covered[system_a_source_key(row)].update(missing)
            if replace_unusable:
                continue
        result.append(row)
    return result


def restore_expanded_preview_aliases(markdown: str, rows: list[dict], link_pattern) -> str:
    """Reconnect an explicitly derived preview if its old row was compacted.

    Present original anchors keep their own excerpts. The normal occurrence
    support gate still checks every redirected claim against the actual quote.
    """
    from kb.citation_marker_context import numeric_marker_is_content

    known={str(r.get('anchor') or '') for r in rows}
    aliases={}
    for row in rows:
        alias=str(row.get('occurrence_preview_anchor') or '')
        if alias and alias not in known and row.get('evidence_source')=='verified_source_excerpt' and _verified_passage({**row,'text':row.get('evidence_quote')},str(row.get('source_path') or '')):
            aliases.setdefault(alias,[]).append(row)
    def replace(match):
        candidates=aliases.get(match[2],[])
        if len(candidates)!=1 or numeric_marker_is_content(markdown,match.start()):
            return match[0]
        row=candidates[0]
        if str(row.get('num') or '')!=match[1]:
            return match[0]
        return match[0].replace('#'+match[2],'#'+str(row['anchor']),1)
    return link_pattern.sub(replace,markdown)
