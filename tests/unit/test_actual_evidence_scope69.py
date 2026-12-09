from __future__ import annotations

import re
import pytest
from api.claim_passage_plan import _supports
from api.collective_citation_occurrences import complete_collective_citations
from api.method_relation_copy import method_relation_copy
from kb.loss_identity_scope import prune_unverified_scope_assertions
from portable_source_rows61 import local_rows
from captured_data69 import BAD_PAIRS, COMPARISONS, WRONG_TARGET, RESIDUAL_QUOTE
from kb.explicit_premise_relations import explicit_premises_covered


@pytest.mark.parametrize('case',BAD_PAIRS,ids=lambda c:c['id'])
def test_actual_displayed_excerpt_cannot_borrow_missing_relations(case):
    assert not _supports(case['claim'],case['quote'],case['heading'],case['source'])
    assert not _supports(case['claim'],case['quote'],case['heading'],case['source'],binding_meta={
        'citation_plan_evidence_selection_reason':'prompt_contract_block','primary_block_id':'provided',
        'primary_anchor_id':'provided','page_start':2})


@pytest.mark.parametrize('case',COMPARISONS,ids=lambda c:c['id'])
def test_first_comparison_requires_both_sources_or_no_joint_link(case,tmp_path):
    rows=local_rows(tmp_path,case['rows'])
    plan={'slots':[{**r,'preferred_system':'system_a'} for r in rows], 'per_paragraph_budget':case['budget']}
    body=complete_collective_citations(case['body'],rows,plan)
    first=body.split('\n\n')[0]
    anchors=re.findall(r'\[\d+\]\(#(kb-cite-[^\s)]+)',first)
    sources={r['source_name'] for r in rows if r['anchor'] in anchors}
    assert not anchors or len(sources)==2
    assert 'Self2Self' in body or 'DnCNN' in body
    assert len({r['source_name'] for r in rows})==2


@pytest.mark.parametrize('text',[WRONG_TARGET, 'The network estimates the expectation of the doubly-noisy target Y given Z [1].'])
def test_wrong_target_role_is_removed_even_without_a_link(text):
    plan={'slots':[{'source_name':'noisier2noise.pdf'}]}
    assert 'doubly-noisy target' not in prune_unverified_scope_assertions(text,plan)


def test_correct_input_and_target_are_preserved():
    text='The doubly-noisy input Z is used to predict the singly-noisy target Y [1].'
    assert prune_unverified_scope_assertions(text,{'slots':[{'source_name':'noisier2noise.pdf'}]})==text


def test_residual_card_copy_describes_only_the_explicit_operation():
    copy=method_relation_copy(RESIDUAL_QUOTE)
    assert copy and all(len(x)>15 for x in copy)
    assert '残差' in copy[0] and '减' in copy[0]
    assert method_relation_copy('We do not adopt the residual learning formulation to train a residual mapping R(y) ≈v, and then we have x = y −R(y).') is None


@pytest.mark.parametrize('claim,quote',[
    ('The measurement is unbiased.','Suppose x is an unbiased estimator of y.'),
    ('The noise is independent of its complement given y.','The noise in J is independent of the noise in its complement, conditional on y.'),
    ('Both have the same distribution and are independent samples.','The noise components are independent samples from the same distribution.'),
    ('两张内容相同、噪声独立的图像。','Two images capturing the same content with independent noises can be acquired.'),
    ('这三项列为单个模型可处理的通用任务。','A single model for three general image denoising tasks.'),
])
def test_explicit_correct_premises_survive(claim,quote):
    assert explicit_premises_covered(claim,quote)


def test_correct_last_sentence_is_not_the_preceding_uncited_paragraph():
    case=next(x for x in BAD_PAIRS if x['id']=='hybrid_local-pair-n2n-n2v-data')
    claim='N2V 则声称可应用于既无噪声图像对、也无干净目标的数据。'
    assert _supports(claim,case['quote'],case['heading'],case['source'])


def test_public_residual_card_contract_uses_the_actual_evidence():
    from api.reference_card_quality import attach_ref_card_polish_contract
    ui=attach_ref_card_polish_contract({'render_locale':'zh','summary_line':'','why_line':'',
        'primary_evidence':{'snippet':RESIDUAL_QUOTE}})
    assert '残差' in ui['summary_line'] and '减' in ui['summary_line']
    assert len(ui['why_line'])>20


def test_applicability_does_not_establish_sampling_and_augmentation():
    quote=next(x['evidence_quote'] for x in COMPARISONS[0]['rows'] if x['block_id'].endswith('_00016'))
    claim='Noisier2Noise 处理的是额外采样并叠加的合成噪声与原有噪声之间的关系。'
    assert not _supports(claim,quote,'2. Related Work','noisier2noise.pdf')
    assert explicit_premises_covered('作者可以额外采样一份合成噪声。','Because the distribution is known, we can draw an additional synthetic noise sample.')


def test_fully_qualified_retrieval_limitation_is_not_a_source_assertion():
    from kb.claim_source_eligibility import retrieval_limit_claim
    assert retrieval_limit_claim('The current retrieved evidence cannot fully establish either condition: the snippets are partial.')


@pytest.mark.parametrize('claim',[
    'Missing snippets do not prove that either paper contains no such comparison.',
    'Proposition 1 begins "Suppose x is an unbiased estimator of y, i.e." — the retrieved text cuts off before the defining equation, so the exact sense of unbiasedness is not stated in the retrieved evidence.',
    '证据边界：当前检索片段只给出 Self2Self 命题1 的前提与结论式，以及 Noisier2Noise 的适用噪声类型与采样要求。',
])
def test_actual_retrieval_boundaries_do_not_borrow_a_paper_assertion(claim):
    from kb.claim_source_eligibility import retrieval_limit_claim
    assert retrieval_limit_claim(claim)


def test_complete_source_assertions_stay_eligible():
    from kb.claim_source_eligibility import retrieval_limit_claim
    assert not retrieval_limit_claim('Suppose x is an unbiased estimator of y.')
    assert not retrieval_limit_claim('The paper compares the denoising methods in its experiments.')


def test_elided_quote_does_not_supply_the_missing_noise_subject():
    quote='dent from the noise in its complement J c , conditional on y .'
    assert explicit_premises_covered('The text reads "…independent from the noise in its complement $J^c$, conditional on $y$."',quote)
    assert not explicit_premises_covered('Conditional independence means the noise in subset J is independent of its complement given y.',quote)


@pytest.mark.parametrize('negated',[False,True])
def test_english_l2_card_keeps_its_actual_expectation_condition(negated):
    from api.source_relation_copy import source_relation_copy
    quote=('A property of L2 minimization is that optimal network parameters remain unchanged if '
           'input-conditioned target distributions are replaced with distributions with the same conditional expected values.')
    if negated:quote=quote.replace('remain unchanged','do not remain unchanged')
    copy=source_relation_copy(quote,prefer_zh=False)
    assert bool(copy) is not negated
    if copy:assert 'conditional expectation' in copy[0] and 'ranking' in copy[1]


@pytest.mark.parametrize('valid',[True,False])
def test_missing_display_name_cannot_place_comparison_core_under_another_source(tmp_path,valid):
    from pathlib import Path
    from kb.requested_core_evidence import ensure_requested_core_evidence
    picked=[next(x for x in COMPARISONS[0]['rows'] if x['block_id'].endswith(suffix))
            for suffix in ('_00058','_00016')]
    rows=local_rows(tmp_path,picked)
    slots=[{**x,'preferred_system':'system_a','candidate_hits':[i]} for i,x in enumerate(rows,1)]
    if not valid:slots[1]['anchor_id']='stale'
    hits=[{'text':x['evidence_quote'],'meta':{k:v for k,v in x.items() if k!='source_name'}} for x in rows]
    answer='## Self2Self\n\nSelf2Self requires independent noise components [1].'
    out=ensure_requested_core_evidence(answer,prompt='比较 Self2Self 与 Noisier2Noise：后者可处理空间相关噪声吗？',
        citation_plan={'slots':slots},answer_hits=hits,slot_hit_numbers=lambda slot,_hits:slot['candidate_hits'])
    if valid:
        assert '## '+Path(rows[1]['source_path']).name in out
        assert rows[1]['evidence_quote'] in out and '空间相关噪声' in out
    else:assert rows[1]['evidence_quote'] not in out


@pytest.mark.parametrize('valid',[True,False])
def test_comparison_keeps_the_provided_unpaired_training_requirement(tmp_path,valid):
    from kb.requested_core_evidence import ensure_requested_core_evidence
    from render_data66 import CASES
    picked=[]
    for name in ('noise2noise.pdf','noise2void.pdf'):
        picked.append(next(x for x in CASES['reporter']['rows'] if x['source_name']==name))
    rows=local_rows(tmp_path,picked)
    slots=[{**x,'preferred_system':'system_a','candidate_hits':[i]} for i,x in enumerate(rows,1)]
    if not valid:slots[1]['anchor_id']='stale'
    hits=[{'text':x['evidence_quote'],'meta':x} for x in rows]
    answer='Noise2Noise needs two observations [1]. Noise2Void uses a single noisy image [2].'
    out=ensure_requested_core_evidence(answer,prompt='比较 Noise2Noise 与 Noise2Void：没有干净目标时，它们分别还需要怎样的训练观测？为什么单张噪声图像场景更适合后者？',citation_plan={'slots':slots},answer_hits=hits,slot_hit_numbers=lambda s,h:s['candidate_hits'])
    if valid:
        assert 'neither noisy image pairs nor clean target images are available' in out
        assert out.count('[2]')==2 and out.startswith(answer)
    else:assert out==answer
    from api.declared_training_role import retain_declared_unpaired_observations
    rec={'meta':{'canonical_hit_paths':[x['source_path'] for x in rows], 'answer_quality':{'citation_plan':{'slots':slots}}}}
    pack={'prompt':'比较 Noise2Noise 与 Noise2Void：没有干净目标时，它们分别还需要怎样的训练观测？','hits':hits}
    retained=retain_declared_unpaired_observations(rec,pack,answer)
    assert ('neither noisy image pairs nor clean target images are available' in retained)==valid
    assert retain_declared_unpaired_observations(rec,{**pack,'hits':list(reversed(hits))},answer)==answer
