from __future__ import annotations

import pytest

from kb.source_blocks import load_source_blocks_cached
from kb.source_domain_terms import normalize_verified_source_terms


def _normalize(tmp_path, answer):
    quote='Training using the L 2 loss, the network learns to output the average of all plausible explanations.'
    source=tmp_path/'paper.md';source.write_text('# Paper\n\n<!-- kb_page: 1 -->\n\n'+quote,encoding='utf8')
    block=next(b for b in load_source_blocks_cached(source) if b['kind']=='paragraph')
    slot={**block,'source_path':str(source),'evidence_quote':quote}
    return normalize_verified_source_terms(answer,prompt='Which statistics minimize the L2 and L1 losses in scalar estimation?',citation_plan={'slots':[slot]})


@pytest.mark.parametrize('wrap',[lambda text:"'"+text+"'",lambda text:'‘'+text+'’',lambda text:text.replace('average',"'average'"),lambda text:text.replace('average','‘average’')])
def test_statistic_naming_preserves_valid_single_quoted_source_text(tmp_path,wrap):
    quote='Training using the L 2 loss, the network learns to output the average of all plausible explanations.'
    answer=wrap(quote)
    assert _normalize(tmp_path,answer)==answer


@pytest.mark.parametrize('possessive',["paper's",'paper’s'])
def test_an_ordinary_possessive_is_not_an_open_source_quotation(tmp_path,possessive):
    answer=f"The {possessive} L2 loss leads the network to output the average of all plausible explanations."
    assert _normalize(tmp_path,answer)==answer.replace('average','arithmetic mean (average)')
