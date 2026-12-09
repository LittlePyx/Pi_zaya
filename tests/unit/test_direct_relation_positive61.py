from __future__ import annotations

import pytest
from api.claim_passage_plan import _supports
from direct_support_pairs61 import POSITIVE


@pytest.mark.parametrize("row",POSITIVE,ids=lambda row:row["name"])
def test_actual_complete_passages_keep_their_faithful_claims(row):
    assert _supports(row["claim"],row["quote"],row["heading"],row["source"],binding_meta=row["proof"])
