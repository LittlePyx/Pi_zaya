from __future__ import annotations

import pytest
from api.claim_passage_plan import _supports

OBSERVED = {'claim': '对噪声 $n$ 的假设：在给定信号 $s$ 的条件下，噪声是逐像素独立的，即条件分布满足 $p(n\\mid s)=\\prod i p(n i\\mid s i)$ 。',
 'quote': 'In this work we make two simple statistical assumptions: ( i ) the signal s is not pixel-wise '
          'independent, ( ii ) the noise n is conditionally pixel-wise independent given the signal s .',
 'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / 1 Introduction',
 'source': 'noise2void.pdf',
 'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
           'primary_block_id': 'blk_70f5d5390748_00013',
           'primary_anchor_id': 'p_00007',
           'page_start': 2}}
FORMULA = r'p(n\mid s)=\prod_i p(n_i\mid s_i)'


def _support(claim,quote):
    return _supports(claim,quote,OBSERVED['heading'],OBSERVED['source'],binding_meta=OBSERVED['proof'])


def test_actual_density_identity_cannot_borrow_a_plain_conditional_independence_statement():
    assert not _support(OBSERVED['claim'],OBSERVED['quote'])


@pytest.mark.parametrize('formula',[FORMULA, r'p(n\mid s)=\prod_i p(n_i\mid s)',r'p(s\mid n)=\prod_i p(n_i\mid s_i)'])
def test_a_formal_density_product_requires_the_actual_operands_and_conditioning_variables(formula):
    claim='Noise is conditionally pixel-wise independent given the signal, with $'+formula+'$.'
    assert not _support(claim,OBSERVED['quote'])


def test_a_broken_product_glyph_cannot_be_reconstructed_as_the_claimed_formula():
    broken=OBSERVED['quote']+r' p(n | s) = Yp(n_{i}|s_{i}).(3)i'
    assert not _support('噪声在给定信号条件下逐像素独立，即 $'+FORMULA+'$。',broken)


@pytest.mark.parametrize('formula',[FORMULA,r'p\left(n\mid s\right)=\prod_{i}p\left(n_i\mid s_i\right)'])
def test_a_faithful_explicit_density_identity_survives_cosmetic_math_formatting(formula):
    quote=OBSERVED['quote']+' The conditional density factorizes as $'+FORMULA+'$.'
    assert _support('Noise is conditionally pixel-wise independent given the signal, with $'+formula+'$.',quote)


@pytest.mark.parametrize('formula',[r'p(n\mid s)=\prod_i p(n_i\mid s)',r'p(n\mid s)=\prod_i p(n_i\mid s_i)+1'])
def test_even_an_explicit_source_identity_cannot_back_a_changed_condition_or_extra_term(formula):
    quote=OBSERVED['quote']+' The conditional density factorizes as $'+FORMULA+'$.'
    assert not _support('Noise is conditionally pixel-wise independent given the signal, with $'+formula+'$.',quote)


def test_the_natural_language_noise_condition_remains_directly_supported():
    assert _support('在给定信号的条件下，噪声逐像素独立。',OBSERVED['quote'])


def _inputs(tmp_path):
    from kb.source_blocks import load_source_blocks_cached
    path=tmp_path/'Noise2Void.md';path.write_text('# Assumptions\n\n<!-- kb_page: 2 -->\n\n'+OBSERVED['quote'],encoding='utf8')
    block=next(b for b in load_source_blocks_cached(path) if b['kind']=='paragraph')
    row={**block,'source_path':str(path),'source_name':'Noise2Void.pdf','text':block['raw_text']}
    slot={**row,'preferred_system':'system_a','evidence_quote':row['text'],'candidate_hits':[1]}
    hit={'text':row['text'],'meta':{**row,'source_passages':[row],'citation_plan_evidence_authoritative':True,'citation_plan_full_evidence_quote':row['text'],'citation_plan_evidence_selection_reason':'prompt_contract_block','primary_block_id':block['block_id'],'primary_anchor_id':block['anchor_id']}}
    return dict(citation_plan={'slots':[slot]},answer_hits=[hit])


def test_removing_the_unprovided_formula_does_not_erase_the_requested_noise_conditions(tmp_path):
    from kb.claim_evidence_runtime import audit_and_repair_claim_evidence
    from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms
    kwargs=_inputs(tmp_path);prompt='Noise2Void 对真实信号和噪声分别做了哪些统计假设？'
    repaired,_=audit_and_repair_claim_evidence(OBSERVED['claim']+' [1]',kwargs['answer_hits'],allowed_citation_numbers={1},drop_unsupported_high_risk_claims=True,drop_unsupported_unplanned_claims=True,enforce_user_visible_binding=True)
    completed=_normalize_citation_plan_supported_terms(repaired,prompt=prompt,**kwargs)
    result,_=audit_and_repair_claim_evidence(completed,kwargs['answer_hits'],allowed_citation_numbers={1},drop_unsupported_high_risk_claims=True,drop_unsupported_unplanned_claims=True,enforce_user_visible_binding=True)
    assert r'\prod' not in result
    assert '信号不是逐像素独立' in result and '噪声逐像素条件独立' in result
    assert '[1]' in result
    assert _normalize_citation_plan_supported_terms(completed,prompt=prompt,**kwargs)==completed


def test_a_stale_premise_locator_cannot_restore_the_requested_conditions(tmp_path):
    from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms
    kwargs=_inputs(tmp_path);kwargs['citation_plan']['slots'][0]['anchor_id']='invented'
    result=_normalize_citation_plan_supported_terms('## Answer',prompt='Noise2Void 对真实信号和噪声分别做了哪些统计假设？',**kwargs)
    assert '信号不是逐像素独立' not in result


def test_a_denied_statistical_premise_cannot_gain_completion_priority():
    from kb.requested_core_evidence import requested_core_score
    assert requested_core_score('What statistical assumptions apply to the signal and noise?','It is false that '+OBSERVED['quote'])==0


def test_a_typeset_whitespace_change_does_not_duplicate_a_verified_retained_quote(tmp_path):
    import re
    from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms
    kwargs=_inputs(tmp_path)
    formatted=re.sub(r'\(\s*(i+)\s*\)',r'(\1)',OBSERVED['quote']).replace('s .','s.')
    original='已核对的原文要点：原文的两条统计假设是：信号不是逐像素独立的；给定信号后，噪声逐像素条件独立。"'+formatted+'".'
    prompt='Noise2Void 对真实信号和噪声分别做了哪些统计假设？'
    result=_normalize_citation_plan_supported_terms(original,prompt=prompt,**kwargs)
    assert result.count('In this work we make')==1
    assert '[1]' in result
    assert _normalize_citation_plan_supported_terms(result,prompt=prompt,**kwargs)==result
