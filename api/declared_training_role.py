from __future__ import annotations

import re
from kb.evidence_term_mapping import specific_method_identities
from kb.provided_premises import _source_identity
from kb.requested_core_evidence import _append_core_literal

_ROLE = re.compile(r'(?i:\bWe\s+then\s+train\s+the\s+network\s+to\s+predict)\s+Y\s+(?i:given)\s+Z\s+(?i:as\s+input)')
_TARGET_Y = re.compile(r'(?i:\btraining\s+target\s+is\s+(?:the\s+)?(?:(?:singly[- ]noisy|observed\s+noisy|noisy)\s+(?:observation|image|realization)\s+)?)Y\b|训练目标(?:是|为)\s*(?:观测到的)?(?:单次|单份|单张)?(?:含噪|带噪)?(?:图像|观测)?\s*Y(?![A-Za-z])')
_WRONG_ROLE = re.compile(r'(?i:\btraining\s+target\s+is\s+(?:the\s+)?(?:(?:clean|unseen)\s+){0,2}(?:image\s+)?)X\b|(?i:\binput\s*(?:is|=|:)\s*(?:the\s+)?)[XY]\b|训练目标(?:是|为)\s*(?:干净|未观测到的)?(?:图像|信号)?\s*X(?![A-Za-z])')


def retain_declared_training_role(rec: dict, ref_pack: dict, answer: str) -> str:
    """Expose an already asserted role using its own declared literal source.

    A composite or unprovided figure attribution can correctly lose its link
    while leaving no training-role card. Keep the original answer unchanged
    and quote only the existing, fully located primary training passage. This
    does not infer another source, repair conflicting coordinates or relax a
    claim support gate.
    """
    from api.claim_passage_plan import message_citation_plan,_literal_verified_passage,_supports

    plain=answer.replace('$','').replace('**','')
    if specific_method_identities(plain)!={'noisier2noise'} or not _TARGET_Y.search(plain) or _WRONG_ROLE.search(plain):
        return answer
    canonical=list((rec.get('meta') or {}).get('canonical_hit_paths') or [])
    hits=list(ref_pack.get('hits') or [])
    if len(canonical)!=1 or not hits:
        return answer
    source=str(canonical[0]);identity=_source_identity(source)
    if {_source_identity(str((h.get('meta') or {}).get('source_path') or '')) for h in hits}!={identity}:
        return answer
    if not re.search(r'(?i)\bNoisier2Noise\b',source+' '+str((hits[0].get('meta') or {}).get('source_name') or '')):
        return answer
    choices={}
    for slot in message_citation_plan(rec).get('slots') or []:
        quote=str(slot.get('evidence_quote') or '')
        if slot.get('preferred_system')!='system_a' or not _ROLE.search(quote):
            continue
        if _source_identity(str(slot.get('source_path') or ''))!=identity:
            return answer
        passage=_literal_verified_passage({**slot,'text':quote},source)
        if not passage or specific_method_identities(quote)-{'noisier2noise'}:
            return answer
        if not _supports(quote,quote,str(passage.get('heading_path') or ''),str(slot.get('source_name') or source)):
            return answer
        key=tuple(passage.get(k) for k in ('block_id','anchor_id','heading_path','page_start','page_end'))+(quote,)
        choices[key]=(quote,slot)
    if len(choices)!=1:
        return answer
    quote,slot=next(iter(choices.values()))
    return _append_core_literal(answer,quote,1,identity,'declared_training_role',hits,answer)


def retain_declared_unpaired_observations(rec: dict, ref_pack: dict, answer: str) -> str:
    """Keep the requested comparison requirement from its existing source plan."""
    from api.claim_passage_plan import message_citation_plan
    from kb.requested_core_evidence import ensure_requested_core_evidence

    prompt=str(ref_pack.get('prompt') or '')
    if not (re.search(r'Noise2Noise',prompt,re.I) and re.search(r'Noise2Void',prompt,re.I)
            and re.search(r'training\s+observations?|训练观测|单张噪声图像',prompt,re.I)
            and {'noise2noise','noise2void'}<=specific_method_identities(answer)):
        return answer
    canonical=list((rec.get('meta') or {}).get('canonical_hit_paths') or [])
    hits=list(ref_pack.get('hits') or [])
    if len(canonical)!=len(hits) or len(canonical)!=2 or any(
            _source_identity(str(path))!=_source_identity(str((hit.get('meta') or {}).get('source_path') or ''))
            for path,hit in zip(canonical,hits)):
        return answer
    return ensure_requested_core_evidence(answer,prompt=prompt,citation_plan=message_citation_plan(rec),answer_hits=hits,
        slot_hit_numbers=lambda slot,_hits:[i for i,path in enumerate(canonical,1)
            if _source_identity(str(path))==_source_identity(str(slot.get('source_path') or ''))])
