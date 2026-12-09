from __future__ import annotations

import copy
import re
import pytest
from api import chat_render
from api.citation_display_registry import _citation_claim_context
from kb.loss_identity_scope import prune_unverified_scope_assertions
from portable_source_rows61 import local_rows
from render_data66 import CASES, CONTROLS


def _render(tmp_path, monkeypatch, key):
    case=CASES[key]
    indexed={r['captured_key']:r for r in local_rows(tmp_path,case['rows'])}
    slots=[{**s,**indexed[s['captured_key']]} for s in case['slots']]
    plan={'slots':slots,'per_paragraph_budget':case['budget']}
    paths=[next(s['source_path'] for s in slots if s['source_name']==name) for name in case['canonical_names']]
    rec={'id':2,'role':'assistant','content':case['answer'],'meta':{'canonical_hit_paths':paths,
         'answer_quality':{'minimum_ok':True,'citation_plan':plan},'paper_guide_contracts':{'citation_plan':copy.deepcopy(plan)}}}
    hits=[]
    for num,path in enumerate(paths,1):
        rows=[s for s in slots if s['source_path']==path]
        hits.append({'text':rows[0]['evidence_quote'],'meta':{**rows[0],'ref_answer_citation_num':num,
                    'source_passages':[{**s,'text':s['evidence_quote']} for s in rows]}})
    pack={'render_locale':case['locale'],'hits':hits}
    before=copy.deepcopy((rec,pack))
    monkeypatch.setattr('ui.refs_renderer._is_temp_source_path',lambda _p:False)
    monkeypatch.setattr('ui.refs_renderer._load_reference_index_cached',lambda:{})
    monkeypatch.setattr(chat_render,'_effective_reference_render_pack',lambda value:value)
    monkeypatch.setattr(chat_render,'_answer_aligned_reference_render_pack',lambda value,*args:value)
    monkeypatch.setattr(chat_render,'_effective_citation_render_locale',lambda value:case['locale'])
    out=chat_render.enrich_messages_with_reference_render([{'id':1,'role':'user','content':case['question']},rec],{1:pack},conv_id='observed66')[-1]
    assert (rec,pack)==before
    assert out['content']==case['answer']
    assert out['cite_details']
    cards={c['anchor']:c for c in out['cite_details']}
    for m in re.finditer(r'\[(\d+)\]\(#(kb-cite-[^\s)]+)\s+"([^"]*)"\)',out['rendered_body']):
        card=cards[m[2]]
        if card.get('evidence_source')=='verified_source_excerpt':
            assert f'ref {card["num"]}' in m[3]
            assert card['heading_path'].replace('"',"'") in m[3]
    return out


def _occurrences(out):
    body=out['rendered_body'];cards={c['anchor']:c for c in out['cite_details']}
    return [(_citation_claim_context(body,m.start(),m.end()),cards[m[1]])
            for m in re.finditer(r'\[\d+\]\(#(kb-cite-[^\s)]+)(?:\s+"[^"]*")?\)',body)]


def test_first_recovery_operation_uses_the_operation_not_prediction_only(tmp_path,monkeypatch):
    out=_render(tmp_path,monkeypatch,'recovery')
    first=out['rendered_body'].split('The paper states')[0]
    assert '#kb-cite-' in first
    rows=[(c,q) for c,q in _occurrences(out) if "raw output" in c and 'doubling' in c]
    assert rows
    assert all('doubling' in q['evidence_quote'] and 'subtracting its input' in q['evidence_quote'] for c,q in rows)


def test_paired_requirement_occurrences_need_the_complete_requirement_sentence(tmp_path,monkeypatch):
    rows=[(c,q) for c,q in _occurrences(_render(tmp_path,monkeypatch,'paired')) if 'remove the requirement of paired noisy training data' in c]
    assert rows
    assert all('remove the requirement of paired noisy training data' in q['evidence_quote'] for c,q in rows)


def test_performance_comparison_uses_the_full_performance_passage(tmp_path,monkeypatch):
    rows=[(c,q) for c,q in _occurrences(_render(tmp_path,monkeypatch,'performance')) if 'accuracy' in c and 'impaired' in c]
    assert rows
    assert all('accuracy' in q['evidence_quote'] and 'impaired' in q['evidence_quote'] for c,q in rows)


def test_median_radius_cannot_borrow_the_wavelet_caption(tmp_path,monkeypatch):
    out=_render(tmp_path,monkeypatch,'calibration')
    for claim,card in _occurrences(out):
        if 'donut median' in claim or '滤波半径' in claim:
            assert 'median' in card['evidence_quote'].lower()
            assert 'radius' in card['evidence_quote'].lower()
    assert any('wavelet' in c['evidence_quote'].lower() for c in out['cite_details'])


def test_group_independence_does_not_deny_independence_within_the_measurement(tmp_path,monkeypatch):
    body=_render(tmp_path,monkeypatch,'measurement')['rendered_body']
    assert 'not independence of the components within a single measurement' not in body
    assert 'unbiased estimator' in body and 'conditional on the true signal' in body


def test_missing_function_restriction_does_not_assert_the_loss_identity(tmp_path,monkeypatch):
    body=_render(tmp_path,monkeypatch,'missing_function')['rendered_body']
    assert 'Under these conditions' not in body
    assert 'f(x) - x' not in body
    assert 'unbiased estimator' in body and 'conditional on the true signal' in body


def test_reporting_paper_owns_the_reported_comparison(tmp_path,monkeypatch):
    out=_render(tmp_path,monkeypatch,'reporter')
    for claim,card in _occurrences(out):
        if 'Noise2Void 论文复述' in claim:
            assert 'noise2void' in card['source_name'].lower()
    assert len({c['source_name'] for c in out['cite_details']})==2


def test_joint_conditional_claim_does_not_use_one_abstract_as_both_papers(tmp_path,monkeypatch):
    out=_render(tmp_path,monkeypatch,'collective')
    assert '这一前提就不满足' not in out['rendered_body']
    for claim,card in _occurrences(out):
        if '两篇论文都' in claim:
            assert 'conditional on the true signal' in card['evidence_quote'] or 'given the signal' in card['evidence_quote']
    assert len({c['source_name'] for c in out['cite_details']})==2


def test_anaphoric_training_target_is_not_proved_by_recovery_alone(tmp_path,monkeypatch):
    out=_render(tmp_path,monkeypatch,'target_role')
    assert 'Removing the correction would change what the network is asked to output' not in out['rendered_body']
    for claim,card in _occurrences(out):
        if 'training target' in claim:
            quote=card['evidence_quote']
            assert 'predict Y given Z as input' in quote or ('train' in quote.lower() and 'target' in quote.lower())


@pytest.mark.parametrize('key',list(CONTROLS))
def test_correct_scoped_theory_controls_remain_unchanged(key):
    control=CONTROLS[key]
    assert prune_unverified_scope_assertions(control['answer'],control['plan'])==control['answer']


def test_dropout_implementation_does_not_survive_with_only_noise_assumptions(tmp_path,monkeypatch):
    out=_render(tmp_path,monkeypatch,'dropout')
    assert 'Bernoulli 采样可视为' not in out['rendered_body']
    assert 'independent and of zero mean' in out['rendered_body']


def test_extra_noise_draw_cannot_use_an_applicability_only_quote(tmp_path,monkeypatch):
    out=_render(tmp_path,monkeypatch,'noise_draw')
    for claim,card in _occurrences(out):
        if '额外采样一份噪声' in claim:
            assert 'draw' in card['evidence_quote'] or 'sample' in card['evidence_quote']
    assert len({c['source_name'] for c in out['cite_details']})==2


def test_a_named_caption_cannot_use_the_general_correction_note(tmp_path,monkeypatch):
    out=_render(tmp_path,monkeypatch,'omit_caption')
    for claim,card in _occurrences(out):
        if "Figure 2's caption" in claim:
            assert 'Figure 2' in card['evidence_quote']
    assert any('raw output' in c['evidence_quote'] for c in out['cite_details'])


def test_finalization_cannot_leave_an_orphan_target_pronoun_with_recovery_proof(tmp_path,monkeypatch):
    out=_render(tmp_path,monkeypatch,'target_role_finalized')
    assert not out['rendered_body'].lstrip().startswith('it is the singly-noisy realization')
    assert any('doubling' in c['evidence_quote'] for c in out['cite_details'])


def test_same_distribution_and_mutual_independence_needs_a_sample_relation(tmp_path,monkeypatch):
    out=_render(tmp_path,monkeypatch,'noise_relation')
    for claim,card in _occurrences(out):
        if '同分布且相互独立' in claim:
            assert 'M and N' in card['evidence_quote']
        if '第 3.1 节' in claim:
            assert '3.1' in card['heading_path']
    assert any('M and N' in c['evidence_quote'] for c in out['cite_details'])
