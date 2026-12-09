from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from kb.render_computation_cache import memoize_render_computation, quote_binding_inputs, with_render_computation_cache


def test_same_text_score_is_reused_only_during_one_render():
    calls=[]
    @memoize_render_computation
    def score(claim,evidence,*,allow_comparison_scope=False):
        calls.append((claim,evidence,allow_comparison_scope))
        return len(calls)
    @with_render_computation_cache
    def render():
        assert score('same claim','complete quote')==score('same claim','complete quote')
        assert score('same claim','complete quote',allow_comparison_scope=True)==2
        assert score('same claim','changed complete quote')==3
    render();assert len(calls)==3
    score('same claim','complete quote');score('same claim','complete quote')
    assert len(calls)==5


def test_changed_quote_or_heading_or_kind_cannot_reuse_a_binding_score():
    calls=[]
    @memoize_render_computation(key=quote_binding_inputs)
    def score(needle,block):
        calls.append(dict(block));return len(calls)
    @with_render_computation_cache
    def render():
        block={'raw_text':'full literal','kind':'paragraph','heading_path':'Methods'}
        assert score('claim',block)==score('claim',dict(block))==1
        for number,(key,value) in enumerate([('raw_text','different literal'),('kind','equation'),('heading_path','Results')],2):
            block[key]=value;assert score('claim',block)==number
    render()


def test_exception_ends_the_scope_and_nested_renders_share_it():
    calls=[]
    @memoize_render_computation
    def score(value):calls.append(value);return len(calls)
    @with_render_computation_cache
    def nested():return score('same')
    @with_render_computation_cache
    def render():
        assert score('same')==nested()==1
        raise ValueError('render failed')
    with pytest.raises(ValueError):render()
    assert score('same')==2


def test_concurrent_renders_do_not_share_cached_values():
    barrier=Barrier(2);calls=[]
    @memoize_render_computation
    def score(value):calls.append(value);return value
    @with_render_computation_cache
    def render(value):
        barrier.wait();assert score(value)==score(value);return value
    with ThreadPoolExecutor(max_workers=2) as pool:assert list(pool.map(render,['same','same']))==['same','same']
    assert calls==['same','same']


def test_unhashable_inputs_and_capacity_keep_the_original_calculation():
    calls=[]
    @memoize_render_computation
    def score(value):calls.append(value);return value
    @with_render_computation_cache
    def render():
        assert score(['unhashable'])==score(['unhashable'])==['unhashable']
        for number in range(2050):assert score(number)==number
        assert score(2049)==2049
        assert score(0)==0
    render();assert len(calls)==2053


def test_cached_text_score_cannot_rescue_a_changed_physical_source(tmp_path):
    from api.citation_occurrence_support import verified_occurrence_candidates
    from kb.source_blocks import load_source_blocks_cached
    quote='We can therefore recover an estimate of the clean image by doubling our network output and subtracting its input.'
    path=tmp_path/'Noisier2Noise.md';path.write_text('# Method\n\n<!-- kb_page: 3 -->\n\n'+quote,encoding='utf8')
    block=next(b for b in load_source_blocks_cached(path) if b['kind']=='paragraph')
    row={**block,'source_path':str(path),'source_name':'Noisier2Noise.pdf',
         'evidence_quote':quote,'evidence_source':'verified_source_excerpt'}
    @with_render_computation_cache
    def render():
        assert verified_occurrence_candidates(row,[row],quote)==[row]
        path.write_text(path.read_text('utf8').replace('doubling','tripling'),encoding='utf8')
        assert verified_occurrence_candidates(row,[row],quote)==[]
    render()


@pytest.mark.parametrize('text',[
    'ordinary [0,55] interval and **bold** text',
    '噪声在给定信号后条件独立；不得丢掉条件。',
    r'Equation $\|f(x)-x\|^2$ [[CITE:abcd:1]]',
    'another [link](#source)\n\nwith distinct spacing',
    '',
])
def test_scoped_normalization_is_exactly_the_original_text_transformation(text):
    from kb.source_blocks import normalize_inline_markdown,normalize_match_text
    expected=(normalize_inline_markdown(text),normalize_match_text(text))
    @with_render_computation_cache
    def render():
        for value in [text,text+' changed',text]:
            assert normalize_inline_markdown(value)==normalize_inline_markdown.__wrapped__(value)
            assert normalize_match_text(value)==normalize_match_text.__wrapped__(value)
        assert (normalize_inline_markdown(text),normalize_match_text(text))==expected
    render()


def test_actual_relation_checks_keep_the_complete_noise_condition_in_the_key():
    from kb.evidence_binding import explicit_claim_relations_covered
    from kb.explicit_source_details import explicit_source_details_covered
    claim='The noise is conditionally pixel-wise independent given the signal.'
    missing='The noise is pixel-wise independent.'
    @with_render_computation_cache
    def render():
        for predicate in [explicit_source_details_covered,explicit_claim_relations_covered]:
            assert predicate(claim,claim)
            assert not predicate(claim,missing)
            assert predicate(claim,claim)
    render()
