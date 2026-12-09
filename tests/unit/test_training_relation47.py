from __future__ import annotations

from api.claim_passage_plan import _supports
from kb.explicit_training_assignments import explicit_training_assignments_covered

CLAIM = 'It also notes that training on these Bernoulli-sampled pairs is closely related to training on a sampled instance $\\widehat{\\boldsymbol{y}} m$ against the ground truth $\\boldsymbol{x}$, especially when many such pairs are used .'
DEFINITION = 'where $\\odot$ denotes the element-wise multiplication and $\\boldsymbol{b}$ denotes one instance of binary Bernoulli vector whose entries are independently sampled from a Bernoulli distribution with probability $p \\in (0, 1)$. Then, a set of image pairs $\\{(\\widehat{\\boldsymbol{y}}_m, \\overline{\\boldsymbol{y}}_m)\\}_{m=1}^M$ is defined as: for each $m$,\n$$\n\\widehat{\\boldsymbol{y}}_m := \\boldsymbol{b}_m \\odot \\boldsymbol{y}; \\quad \\overline{\\boldsymbol{y}}_m := (\\mathbf{1} - \\boldsymbol{b}_m) \\odot \\boldsymbol{y}. \\tag{6}\n$$'
RELATION = 'Clearly, the Bernoulli sampling we adopt can avoid the convergence of the NN to an identity mapping. Furthermore, training with the pairs of Bernoulli sampled instances $\\{\\widehat{\\boldsymbol{y}}_m, \\overline{\\boldsymbol{y}}_m\\}$ is very related to training with the pairs of a Bernoulli sampled instance $\\widehat{\\boldsymbol{y}}_m$ and the ground truth $\\boldsymbol{x}$, especially when many such pairs are used for training. See the following proposition.'

def test_mask_pair_definition_cannot_establish_a_clean_training_relation():
    assert not _supports(CLAIM,DEFINITION,'','self2self.pdf')


def test_the_actual_training_relation_keeps_ordinary_support():
    assert _supports(CLAIM,RELATION,'','self2self.pdf')


def test_training_assignment_check_requires_the_relation_itself():
    assert not explicit_training_assignments_covered(CLAIM,DEFINITION)


def test_training_assignment_check_preserves_the_direct_relation():
    assert explicit_training_assignments_covered(CLAIM,RELATION)
