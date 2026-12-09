from __future__ import annotations
import pytest
from api.claim_passage_plan import _supports
from relation_data66 import NEGATIVE,POSITIVE

@pytest.mark.parametrize('name',list(NEGATIVE))
def test_actual65_displayed_excerpt_cannot_prove_the_missing_relation(name):
 row=NEGATIVE[name]
 assert not _supports(row['claim'],row['quote'],row['heading'],row['source'])

@pytest.mark.parametrize('row',POSITIVE,ids=[r['name'] for r in POSITIVE])
def test_actual_matching_source_still_proves_its_own_relation(row):
 assert _supports(row['claim'],row['quote'],row['heading'],row['source'])
