from __future__ import annotations

from api.citation_display_registry import remap_system_a_citations_for_display
from context_data61 import ROWS
from portable_source_rows61 import local_rows


def test_actual_plural_conclusion_preserves_both_verified_papers(tmp_path):
    row=ROWS[2]
    supplied=local_rows(tmp_path,row['cards'])
    plan={'slots':[{**c,'preferred_system':'system_a'} for c in supplied],'per_paragraph_budget':{'system_a':2}}
    rendered,cards,_=remap_system_a_citations_for_display(row['body'],supplied,citation_plan=plan)
    final=rendered.split('因此它们',1)[1].split('。',1)[0]
    assert final.count('](#')==2
    assert {c['source_name'] for c in cards}=={'noise2self.pdf','noise2void.pdf'}


def test_an_unresolved_plural_pronoun_does_not_authorize_a_second_source(tmp_path):
    row=ROWS[2]
    body=row['body'][row['body'].index('因此它们'):]
    supplied=local_rows(tmp_path,row['cards'])
    plan={'slots':[{**c,'preferred_system':'system_a'} for c in supplied],'per_paragraph_budget':{'system_a':2}}
    rendered,_,_=remap_system_a_citations_for_display(body,supplied,citation_plan=plan)
    assert rendered.split('。',1)[0].count('](#')<=1
