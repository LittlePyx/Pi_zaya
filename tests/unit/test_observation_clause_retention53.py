from __future__ import annotations

import pytest

from api.claim_passage_plan import _supports
from kb.citation_sentences import citation_sentence_spans
from kb.source_blocks import load_source_blocks_cached
from kb.training_observation_scope import scope_training_observation_answer


PREMISE = 'We wish to train a neural network under a fixed, known noise model. We are unable to observe X, but can capture a single noisy realization Y = X + N, where N is drawn from a known noise distribution. Because that distribution is known, we can draw an additional synthetic noise sample M.'
OBSERVATION = r'观测：每个训练图像只需一个含噪实现 $Y \triangleq X + N$，其中 $N \sim \mathcal{A}$，不需要干净图像 $X$，也不需要配对数据 [1]。'


def test_a_supported_observation_is_not_lost_with_unsupported_waivers():
    spans = citation_sentence_spans(OBSERVATION)
    assert ''.join(OBSERVATION[a:b] for a, b in spans) == OBSERVATION
    first = OBSERVATION[spans[0][0]:spans[0][1]]
    assert '不需要' not in first
    assert _supports(first, PREMISE, '', 'paper.pdf')
    assert not _supports(OBSERVATION, PREMISE, '', 'paper.pdf')


def _procedure(tmp_path):
    source = tmp_path/'paper.md'
    quote = 'Given Y, we create a noisier version, Z = Y + M = X + N + M. We then train the network to predict Y given Z as input, using a pixel-wise L2 loss.'
    source.write_text('# Method\n\n<!-- kb_page: 3 -->\n\n'+quote, encoding='utf8')
    block = next(b for b in load_source_blocks_cached(source) if b['kind']=='paragraph')
    slot = {**block, 'source_path':str(source), 'evidence_quote':quote}
    return dict(prompt='For the additive procedure, distinguish network input and target.', citation_plan={'slots':[slot]})


def test_wrong_toy_notation_does_not_remove_the_following_noise_definition(tmp_path):
    good = 'In denoising terms, M is a synthetic noise sample from the same distribution [1].'
    text = '**Why this works.** We estimate X from X + Z [1]. '+good
    result = scope_training_observation_answer(text, **_procedure(tmp_path))
    assert 'estimate X from X + Z' not in result
    assert good in result


@pytest.mark.parametrize('wrapper', ['`{}`', '> {}', '$$\n{}\n$$', '```text\n{}\n```'])
def test_literal_toy_examples_do_not_become_training_assertions(tmp_path, wrapper):
    text = wrapper.format('We estimate X from X + Z.')
    assert scope_training_observation_answer(text, **_procedure(tmp_path)) == text
