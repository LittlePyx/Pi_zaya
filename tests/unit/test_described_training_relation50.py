from __future__ import annotations

from api.claim_passage_plan import _supports
from kb.explicit_training_assignments import explicit_training_assignments_covered

CLAIM = 'Training on these Bernoulli-sampled pairs $\\{\\widehat{\\boldsymbol{y}}_m, \\overline{\\boldsymbol{y}}_m\\}$ is described as closely related to training on a sampled instance $\\widehat{\\boldsymbol{y}}_m$ against the ground truth $\\boldsymbol{x}$, especially when many such pairs are used'
WRONG = 'where $\\|\\cdot\\|_{\\boldsymbol{b}}^2 = \\|(1 - \\boldsymbol{b}) \\odot \\cdot\\|_2^2$. It can be seen that the loss of each pair is measured only on those pixels that are masked by $\\boldsymbol{b}_m$. As the masked pixels are randomly selected using a Bernoulli process, the summation of the loss over all pairs measures the difference over all image pixels.'
DIRECT = 'Clearly, the Bernoulli sampling we adopt can avoid the convergence of the NN to an identity mapping. Furthermore, training with the pairs of Bernoulli sampled instances $\\{\\widehat{\\boldsymbol{y}}_m, \\overline{\\boldsymbol{y}}_m\\}$ is very related to training with the pairs of a Bernoulli sampled instance $\\widehat{\\boldsymbol{y}}_m$ and the ground truth $\\boldsymbol{x}$, especially when many such pairs are used for training. See the following proposition.'

def test_described_relation_rejects_a_mask_loss_explanation():
    assert not _supports(CLAIM, WRONG, '', 'self2self.pdf')


def test_described_relation_keeps_the_direct_explanation():
    assert _supports(CLAIM, DIRECT, '', 'self2self.pdf')


def test_training_predicate_requires_the_described_relation():
    assert not explicit_training_assignments_covered(CLAIM, WRONG)
