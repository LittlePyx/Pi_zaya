from __future__ import annotations

import copy

from api.source_card_contract import compose_source_citation_card
from api.claim_passage_plan import keep_verified_occurrence_excerpt
from kb.source_blocks import load_source_blocks_cached

QUOTE = 'Our observation is that for certain problems this tendency has an unexpected benefit. A trivial, and, at first sight, useless, property of L 2 minimization is that on expectation, the estimate remains unchanged if we replace the targets with random numbers whose expectations match the targets. This is easy to see: Equation ( 3 ) holds, no matter what particular distribution the y s are drawn from. Consequently, the We now experimentally study the practical properties of noisy-target training and identify various cases where clean targets are not needed. We start with standard, simple noise distributions in Sections 3.1 and 3.2 , and continue to the much harder, analytically intractable Monte Carlo noise in image synthesis in Section 3.3 . In Section 3.4 , we observe that image reconstruction from sub-Nyquist spectral samplings in magnetic resonance imaging (MRI) can be learned from corrupted observations only. optimal network parameters\\thetaof Equation(5)also remain unchanged, if input-conditioned target distributions p ( y | x ) are replaced with arbitrary distributions that have the same conditional expected values. This implies that we can, in principle, corrupt the training targets of a neural network with zero-mean noise without changing what the network learns. Combining this with the corrupted inputs from Equation 1 , we are left with the empirical risk minimization task'
CLAIM = '由此推广，只要把输入条件下的目标分布 $p(y\\mid x)$ 换成具有相同条件期望的任意分布，最优网络参数 $\\theta$ 也不变；'


def _inputs(tmp_path):
    path = tmp_path / 'noise2noise.md'
    path.write_text('# Noise2Noise\n\n<!-- kb_page: 2 -->\n\n' + QUOTE, encoding='utf8')
    block = next(b for b in load_source_blocks_cached(path) if b['kind'] == 'paragraph')
    detail = {**block, 'source_path': str(path), 'source_name': 'noise2noise.pdf',
              'anchor': 'conditional-target', 'num': 1, 'citation_route': 'system_a',
              'evidence_source': 'verified_source_excerpt', 'evidence_quote': QUOTE,
              'reader_evidence_quote': QUOTE, 'reader_evidence_source': 'verified_source_block',
              'answer_claim': CLAIM}
    short = 'This implies that we can, in principle, corrupt the training targets of a neural network with zero-mean noise without changing what the network learns.'
    return detail, [{**detail, 'evidence_quote': short}]


def test_composition_keeps_the_actual_conditional_target_span_before_it_can_be_shortened(tmp_path):
    detail, slots = _inputs(tmp_path)
    before = copy.deepcopy((detail, slots))
    current = detail
    for _ in range(3):
        current = compose_source_citation_card(current, slots, render_locale='en')
        assert current['evidence_quote'] == QUOTE
        assert current['card_evidence'] == QUOTE
        assert next(s['text'] for s in current['card_view']['sections'] if s['id'] == 'evidence') == QUOTE
        assert all(current[k] == detail[k] for k in ('source_path', 'block_id', 'anchor_id', 'heading_path', 'page_start', 'page_end'))
    assert (detail, slots) == before


def test_nonliteral_current_text_cannot_be_frozen_using_a_valid_reader_copy(tmp_path):
    detail, slots = _inputs(tmp_path)
    detail['evidence_quote'] = QUOTE.replace('optimal network parameters', 'OPTIMAL NETWORK PARAMETERS')
    assert keep_verified_occurrence_excerpt(detail, slots) is None
