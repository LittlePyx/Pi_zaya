from __future__ import annotations

from kb.claim_pruning_format import repair_pruned_line_emphasis


def test_pruning_one_claim_preserves_the_original_surviving_claims_paper_label():
    original='- **Noise2Void (information trade-off):** An unsupported comparison [2]. It also notes the blind-spot network has less information [2].'
    retained='- It also notes the blind-spot network has less information [2].'
    fixed=repair_pruned_line_emphasis(original,retained)
    assert fixed=='- **Noise2Void (information trade-off):** It also notes the blind-spot network has less information [2].'
    assert 'unsupported comparison' not in fixed


def test_unrelated_or_ambiguous_originals_cannot_lend_a_paper_label():
    retained='- It has less information [2].'
    originals='- **Noise2Void:** It has less information [2].\n- **Noise2Noise:** It has less information [2].'
    assert repair_pruned_line_emphasis(originals,retained)==retained
    assert repair_pruned_line_emphasis('- **Noise2Void:** Some other statement [2].',retained)==retained
