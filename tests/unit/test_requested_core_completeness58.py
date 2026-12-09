from __future__ import annotations

import pytest
from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms
from kb.source_blocks import load_source_blocks_cached

CALIBRATION = 'The same approach can also be used to calibrate traditional image denoising methods such as median filters and non-local means,'
LOSS = 'That is, the self-supervised loss is the sum of the ordinary supervised loss and the variance of the noise. By minimizing over a J-invariant class of functions, we can find the optimal denoising function in the class for our dataset.'
RESIDUAL = 'Rather than directly estimating the latent clean image x, we adopt the residual learning formulation to train a residual mapping R(y) with noisy-clean training image pairs.'
BLIND = 'Figure 1: The receptive field excludes the pixel itself. The network predicts that pixel from its context.'
TRAINING = 'In the proposed method, the network is trained with dropout on pairs of Bernoulli-sampled instances of the input noisy image.'
APPLICABLE = 'Our method is applicable to both pixel-wise i.i.d. white noise and spatially correlated noise.'


def _inputs(tmp_path, sources):
    hits, slots = [], []
    for name, quotes in sources:
        path = tmp_path/(name+'.md')
        path.write_text('# Method\n\n<!-- kb_page: 2 -->\n\n'+'\n\n'.join(quotes), encoding='utf8')
        rows = [{**b, 'source_path':str(path), 'text':b['raw_text']} for b in load_source_blocks_cached(path) if b['kind']=='paragraph']
        slots.append({**rows[0], 'source_name':name+'.pdf', 'preferred_system':'system_a', 'evidence_quote':rows[0]['text'], 'candidate_hits':[len(hits)+1]})
        hits.append({'text':rows[0]['text'], 'meta':{'source_name':name+'.pdf', 'source_path':str(path), 'source_passages':rows}})
    return dict(citation_plan={'slots':slots},answer_hits=hits)


@pytest.mark.parametrize('question,name,quote,needle',[
    ('Which traditional denoisers can this framework calibrate without clean data?', 'Noise2Self', CALIBRATION, 'median filters and non-local means'),
    ('自监督损失与有监督损失相差什么项？', 'Noise2Self', LOSS, 'variance of the noise'),
    ('Noisier2Noise 对空间相关噪声的适用性依赖什么能力？', 'Noisier2Noise', APPLICABLE, 'spatially correlated noise'),
    ('How does Self2Self obtain multiple training instances without an external dataset?', 'Self2Self', TRAINING, 'pairs of Bernoulli-sampled instances'),
])
def test_requested_core_is_restored_after_all_previous_claims_were_removed(tmp_path,question,name,quote,needle):
    kwargs = _inputs(tmp_path,[(name,[quote])])
    result = _normalize_citation_plan_supported_terms('## Answer',prompt=question,**kwargs)
    assert needle in result
    assert '[1]' in result
    assert _normalize_citation_plan_supported_terms(result,prompt=question,**kwargs)==result


def test_explicit_comparison_restores_the_requested_source_not_only_the_surviving_source(tmp_path):
    kwargs=_inputs(tmp_path,[('DnCNN',[RESIDUAL]),('Noise2Void',[BLIND])])
    result=_normalize_citation_plan_supported_terms('Noise2Void excludes the target pixel [2].',prompt='Compare the predicted quantity and training supervision of DnCNN and Noise2Void.',**kwargs)
    assert RESIDUAL in result and '[1]' in result
    assert BLIND in result and '[2]' in result


@pytest.mark.parametrize('damage',['anchor','quote','cross-source','unnamed-comparison'])
def test_missing_or_unrequested_source_evidence_cannot_be_completed(tmp_path,damage):
    kwargs=_inputs(tmp_path,[('DnCNN',[RESIDUAL]),('Noise2Void',[BLIND])])
    prompt='Compare the predicted quantity and training supervision of DnCNN and Noise2Void.'
    slot=kwargs['citation_plan']['slots'][0]
    if damage=='anchor':slot['anchor_id']='invented'
    elif damage=='quote':slot['evidence_quote']='An invented quote with a residual mapping and noisy-clean training image pairs.'
    elif damage=='cross-source':kwargs['answer_hits'][0]['meta']['source_path']=kwargs['answer_hits'][1]['meta']['source_path']
    else:prompt='Compare the predicted quantity and training supervision of these two papers.'
    result=_normalize_citation_plan_supported_terms('Noise2Void excludes the target pixel [2].',prompt=prompt,**kwargs)
    assert RESIDUAL not in result


def test_unsupported_local_elaboration_is_removed_but_the_supported_condition_survives(tmp_path):
    from kb.claim_evidence_runtime import audit_and_repair_claim_evidence
    quote='The signal s is not pixel-wise independent, while the noise is conditionally pixel-wise independent given the signal.'
    kwargs=_inputs(tmp_path,[('Noise2Void',[quote])]);hits=kwargs['answer_hits']
    result,_=audit_and_repair_claim_evidence('信号不是逐像素独立的，即相邻像素之间存在统计依赖。 [1]',hits,allowed_citation_numbers={1},drop_unsupported_high_risk_claims=True,drop_unsupported_unplanned_claims=True)
    assert '信号不是逐像素独立' in result and '[1]' in result
    assert '相邻像素' not in result


@pytest.mark.parametrize('question,quote',[
    ('Which traditional methods can the framework calibrate?', 'It is incorrect to calibrate traditional image denoising methods such as median filters and non-local means.'),
    ('What is the difference between supervised and self-supervised loss?', 'It is false that the self-supervised loss is the sum of the ordinary supervised loss and the variance of the noise.'),
    ('How does Self2Self obtain multiple training instances?', 'In the proposed method, the network is not trained with dropout on the pairs of Bernoulli-sampled instances of the input image.'),
    ('What are unbiasedness and conditional independence here?', 'It is incorrect to assume x is an unbiased estimator of y.'),
])
def test_denied_operations_cannot_gain_core_completion_priority(tmp_path,question,quote):
    from kb.requested_core_evidence import requested_core_score
    assert requested_core_score(question,quote)==0
    kwargs=_inputs(tmp_path,[('paper',[quote])])
    result=_normalize_citation_plan_supported_terms('The supplied excerpt rejects that claim [1].',prompt=question,**kwargs)
    if 'Source-grounded detail' in result:
        assert quote.rstrip('.') in result  # A correctly quoted denial stays a denial.
