from __future__ import annotations

import pytest

from api.claim_passage_plan import _supports
from kb.explicit_source_attribution import source_attribution_covered

PAIRS = [{'id': 'pair-dncnn-n2v-target', 'claim': 'The training target is therefore the residual $y i - x i$, which requires paired clean images .', 'wrong': '(b) In a blind-spot network, as we propose it, the receptive field of each pixel excludes the pixel itself, preventing it from learning the identity. We show that blind-spot networks can learn to remove pixel wise independent noise when they are trained on the same noisy images as input and target.', 'direct': 'The input of our DnCNN is a noisy observation y = x + v. Discriminative denoising models such as MLP [24] and CSF [14] aim to learn a mapping function F(y) = x to predict the latent clean image. For DnCNN, we adopt the residual learning formulation to train a residual mapping R(y) ≈v, and then we have x = y −R(y). Formally, the averaged mean squared error between the desired residual images and estimated ones from noisy input l(Θ) = 1 2N i=1 ∥R(yi; Θ) −(yi −xi)∥2 F (1) can be adopted as the loss function to learn the trainable parameters Θ in DnCNN. Here {(yi, xi)}N i=1 represents N noisy-clean training image (patch) pairs. Fig. 1 illustrates the architecture of the proposed DnCNN for learning R(y). In the following, we explain the architecture of DnCNN and the strategy for reducing boundary artifacts.', 'source': 'dncnn.pdf', 'wrong_source': 'noise2void.pdf'}, {'id': 'n2s-assumptions', 'claim': 'Given a $J$-invariant function $f$ (whose values on $J$ do not depend on $x$ restricted to $J$), the proposition concludes that $f$ minimizing the self-supervision loss satisfies', 'wrong': 'J is a subset of the dimensions, and f is a J-invariant function: it has the property that the value of f(x) restricted to dimensions in J, f(x)J, does not depend on the value of x restricted to J, xJ. This enables self-supervision when the noise in the data is conditionally independent between sets of dimensions.', 'direct': 'That is, the self-supervised loss is the sum of the ordinary supervised loss and the variance of the noise. By minimizing the self-supervised loss over a class of J -invariant functions, one may find the optimal denoiser for a given dataset.', 'source': 'noise2self.pdf', 'wrong_source': 'noise2self.pdf'}]

@pytest.mark.parametrize('pair',PAIRS,ids=lambda p:p['id'])
def test_an_explicit_target_or_objective_needs_more_than_an_input_definition(pair):
    assert not _supports(pair['claim'],pair['wrong'],'',pair['wrong_source'])


@pytest.mark.parametrize('pair',PAIRS,ids=lambda p:p['id'])
def test_the_actual_residual_target_and_objective_spans_remain_supported(pair):
    assert _supports(pair['claim'],pair['direct'],'',pair['source'])


@pytest.mark.parametrize('pair',PAIRS,ids=lambda p:p['id'])
def test_source_attribution_rejects_an_unstated_residual_target_or_objective(pair):
    assert not source_attribution_covered(pair['claim'],pair['wrong'],pair['wrong_source'])
