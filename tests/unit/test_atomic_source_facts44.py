from __future__ import annotations

import pytest

from kb.citation_sentences import citation_sentence_spans
from kb.explicit_source_attribution import source_attribution_covered
from api.claim_passage_plan import _supports
from kb.source_blocks import load_source_blocks_cached
from kb.source_domain_terms import normalize_verified_source_terms


def _parts(text: str) -> list[str]:
    spans = citation_sentence_spans(text)
    assert ''.join(text[a:b] for a,b in spans) == text
    return [text[a:b].strip() for a,b in spans]


def test_observation_is_separate_from_clean_and_paired_data_waivers():
    text = r'每个训练图像只需一个含噪实现 $Y \triangleq X + N$，其中 $N \sim \mathcal{A}$，无需干净图像 $X$，也无需配对噪声图像 [1]。'
    parts = _parts(text)
    assert parts[0].endswith(r'$N \sim \mathcal{A}$，')
    assert all('无需' not in p for p in parts[:1])
    assert '无需干净' in parts[1]


def test_reversed_loss_statistic_order_separates_independent_minimizers():
    parts = _parts('So the two minimizers are the arithmetic mean for L2 and the median for L1.')
    assert len(parts)==2
    assert 'mean for L2' in parts[0] and 'L1' not in parts[0]
    assert parts[1]=='and the median for L1.'


def test_single_observation_and_construction_have_separate_definitions():
    parts = _parts(r'The procedure starts from a single noisy realization $Y \triangleq X + N$ and creates a noisier version $Z \triangleq Y + M = X + N + M$ by adding a synthetic noise sample $M$.')
    assert len(parts)==2
    assert parts[0].endswith(r'$Y \triangleq X + N$')
    assert parts[1].startswith('and creates')


def test_observation_boundary_survives_an_inserted_numeric_marker():
    text = r'每个训练图像只需一个含噪实现 $Y \triangleq X + N$，其中 $N \sim \mathcal{A}$， [1]无需干净图像 $X$，也无需配对噪声图像 [1]。'
    parts = _parts(text)
    assert parts[0].endswith('[1]')
    assert '无需' not in parts[0]
    assert parts[1].startswith('无需干净')


def test_short_statistic_name_still_requires_the_ordinary_support_gate():
    quote = 'Training using the L 2 loss, the network learns to output the average of all plausible explanations.'
    # The short fragment does not meet the ordinary lexical support score;
    # terminology normalization belongs on the already-supported sentence.
    assert not _supports('The minimizer is the arithmetic mean for L2.', quote, '', 'paper.pdf')
    assert not _supports('The minimizer is the geometric mean for L2.', quote, '', 'paper.pdf')
    assert not _supports('The minimizer is the arithmetic mean for L1.', quote, '', 'paper.pdf')


def test_statistic_terminology_needs_its_actual_provided_source(tmp_path):
    source=tmp_path/'paper.md'
    quote='Training using the L 2 loss, the network learns to output the average of all plausible explanations.'
    source.write_text('# Paper\n\n<!-- kb_page: 1 -->\n\n'+quote,encoding='utf8')
    block=next(b for b in load_source_blocks_cached(source) if b['kind']=='paragraph')
    slot={**block,'source_path':str(source),'evidence_quote':quote}
    question='Which statistics minimize the L2 and L1 losses in the scalar estimation example?'
    answer='The L2 loss leads the network to output the average of all plausible explanations [1].'
    normalize=lambda text, row:normalize_verified_source_terms(text,prompt=question,citation_plan={'slots':[row]})
    result=normalize(answer,slot)
    assert result==answer.replace('average','arithmetic mean (average)')
    assert normalize(result,slot)==result
    assert _supports(result,quote,'','paper.pdf')
    assert normalize(answer,{**slot,'anchor_id':'invented'})==answer
    assert normalize(answer,{**slot,'evidence_quote':quote.replace('L 2','L 1')})==answer
    for protected in ['> '+answer,'"'+answer+'"','`'+answer+'`','The L2 loss produces the geometric mean [1].']:
        assert normalize(protected,slot)==protected


@pytest.mark.parametrize('text',[
    'If the mean for L2 and the median for L1 were equal, this would hold.',
    'It is false that the mean for L2 and the median for L1 are always equal.',
    '"The mean for L2 and the median for L1" is a quotation.',
    r'The formula is $Y + N$ and creates $Z = Y + M$.',
])
def test_new_atomic_boundaries_preserve_qualifiers_literals_and_math(text):
    assert len(_parts(text))==1


@pytest.mark.parametrize(('claim','quote'),[
    ('dropout 在文中只被用来解释 Bernoulli 采样实例的构造方式。','Bernoulli sampling of the input image corresponds to dropout on the input layer.'),
    ('无配对只针对干净图像与含噪图像之间的配对关系。','Our training algorithm requires only a single noisy realization of each training image.'),
    ('噪声模型本身仍是训练前提，且需要支持采样。','Our training algorithm requires a statistical model of the noise.'),
    ('DnCNN is designed to predict the residual image, the difference between the noisy observation and the clean image.','The batch normalization technique is introduced to stabilize training. Residual learning and batch normalization can benefit from each other.'),
    ('DnCNN predicts the residual, supervised against noisy–clean pairs.','For DnCNN, we train a residual mapping R(y) ≈ v, and then x = y − R(y).'),
    ('Given x unbiased for y, the noise is conditionally independent across dimensions.','The noise is conditionally independent between sets of dimensions.'),
    ('sigma 表示噪声的标准差。','Assume the noise components are independent and of zero mean. The loss contains the norm of sigma.'),
])
def test_partial_topic_cannot_support_an_extra_explicit_fact(claim,quote):
    assert not source_attribution_covered(claim,quote,'paper.pdf')


@pytest.mark.parametrize(('claim','quote'),[
    ('Our method only uses the input noisy image itself for training.','Our method only uses the input noisy image itself for training.'),
    ('Dropout can be used to construct Bernoulli-sampled instances.','Dropout can be used to construct Bernoulli-sampled instances.'),
    ('DnCNN is designed to predict the residual image.','The proposed DnCNN is designed to predict the residual image.'),
    ('DnCNN is supervised against noisy–clean pairs.','Here {(yi, xi)} represents N noisy-clean training image (patch) pairs.'),
    ('Given x unbiased for y, the noise is conditionally independent across dimensions.','Suppose x is an unbiased estimator of y. The noise is conditionally independent across dimensions.'),
])
def test_explicit_facts_keep_their_actual_support(claim,quote):
    assert source_attribution_covered(claim,quote,'paper.pdf')
