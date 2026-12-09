from __future__ import annotations

import pytest

from api.claim_passage_plan import _supports
from kb.noise_model_prerequisites import noise_model_prerequisites_covered,objective_term_covered


APPLICABILITY='Our method is applicable to both pixel-wise i.i.d. white noise and spatially correlated noise.'
LIMITATION='We also allow spatially correlated noise models, which are problematic for Noise2Void and Noise2Self.'
KNOWN='We are unable to observe X, but are able to capture a single noisy realization Y = X + N, where A is a known noise distribution. Because A is known, we can draw an additional synthetic noise sample M.'
FIXED='We consider a scenario in which we wish to train a neural network to perform image denoising under a fixed, known noise model. '+KNOWN
OBSERVATION='In many image restoration tasks, the expectation of the corrupted input data is the clean target that we seek to restore. We can dispose of the clean targets entirely as long as we observe each source image twice, bar potential numerical issues.'
INVARIANCE='A property of L2 minimization is that on expectation, the estimate remains unchanged if we replace the targets with random numbers whose expectations match the targets.'
BLINDSPOT='input pixel x i at its very location. We term this type of network blind-spot network (see Figure 2b). A blind-spot network can be trained using any of the training schemes described above. Like with a normal network, we can apply the traditional training or N2N, using a clean target, or a noisy target respectively. The blindspot network has a little bit less information available for its predictions, and we can expect its accuracy to be slightly impaired compared to a normal network. Considering however that only one pixel out of the entire receptive field is removed, we can assume it to still perform reasonably well. The essential advantage of the blind-spot architecture is its inability to learn the identity. Let us consider why this is the case. Since we assume the noise to be pixel-wise independent given the signal (see Eq. 3 ), the neighboring pixels carry no information about the value of n i . It is thus impossible for the network to produce an estimate that is better than its a priori expected value (see Eq. 4 ).'
NO_PAIRS='The field of image denoising is currently dominated by discriminative deep learning methods that are trained on pairs of noisy input and clean target images. Recently it has been shown that such methods can also be trained without clean targets. Instead, independent pairs of noisy images can be used, in an approach known as N OISE 2N OISE (N2N). Here, we introduce N OISE 2V OID (N2V), a training scheme that takes this idea one step further. It does not require noisy image pairs, nor clean target images. Consequently, N2V allows us to train directly on the body of data to be denoised and can therefore be applied when other methods cannot. Especially interesting is the application to biomedical im- age data, where the acquisition of training targets, clean or noisy, is frequently not possible. We compare the performance of N2V to approaches that have either clean target images and/or noisy image pairs available. Intuitively, N2V cannot be expected to outperform methods that have more information available during training. Still, we observe that the denoising performance of N OISE 2V OID drops in moderation and compares favorably to training-free denoising methods.'
RECAP="N2V's justification is an independence-based blind-spot argument that removes the pairing requirement at the cost of reduced information and an assumption that structured noise breaks."
PROOF=dict(citation_plan_evidence_selection_reason='prompt_contract_block',primary_block_id='block',primary_anchor_id='p_1',page_start=1)


@pytest.mark.parametrize('claim',[
    '而依赖像素独立假设的方法在空间相关噪声下会遇到困难。',
    'Methods relying on pixel-independent noise struggle with spatially correlated noise.',
])
def test_applicability_does_not_establish_other_methods_difficulty(claim):
    assert not _supports(claim,APPLICABILITY,'Related Work','noisier2noise.pdf',binding_meta=PROOF)
    assert _supports(claim,LIMITATION,'Related Work','noisier2noise.pdf',binding_meta=PROOF)


@pytest.mark.parametrize('claim',[
    '方法设定噪声模型固定且已知。',
    'The method assumes a fixed, known noise model.',
])
def test_fixed_model_modifier_needs_the_supplied_model_setup(claim):
    assert not noise_model_prerequisites_covered(claim,KNOWN)
    assert noise_model_prerequisites_covered(claim,FIXED)


@pytest.mark.parametrize('claim',[
    '注意这里的期望不变是 L2 损失下的性质。',
    'Under L2 minimization the estimate is unchanged on expectation.',
])
def test_observation_requirements_do_not_prove_l2_invariance(claim):
    assert not objective_term_covered(claim,OBSERVATION)
    assert objective_term_covered(claim,INVARIANCE)


@pytest.mark.parametrize('quote',[BLINDSPOT,NO_PAIRS])
def test_a_compound_recap_cannot_borrow_half_of_its_scientific_support(quote):
    heading='Noise2Void - Learning Denoising from Single Noisy Images / 3 Methods / 3.3 Noise2Noise Training'
    assert not _supports(RECAP,quote,heading,'noise2void.pdf')


def test_each_actual_n2v_fact_keeps_its_own_direct_support():
    assert _supports('Noise2Void does not require noisy image pairs, nor clean target images.',NO_PAIRS,'Abstract','noise2void.pdf',binding_meta=PROOF)
    claim='The blind-spot justification assumes noise is pixel-wise independent given the signal.'
    assert _supports(claim,BLINDSPOT,'Method','noise2void.pdf',binding_meta=PROOF)
    assert not _supports(claim,NO_PAIRS,'Abstract','noise2void.pdf',binding_meta=PROOF)
