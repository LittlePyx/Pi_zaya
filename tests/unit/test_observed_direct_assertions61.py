from __future__ import annotations

import pytest
from api.claim_passage_plan import _supports
from direct_support_pairs61 import NEGATIVE


@pytest.mark.parametrize('row', NEGATIVE, ids=lambda row: row['name'])
def test_actual_displayed_claim_requires_all_of_its_asserted_relations(row):
    assert not _supports(row['claim'],row['quote'],row['heading'],row['source'],binding_meta=row['proof'])
