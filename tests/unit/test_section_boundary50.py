from __future__ import annotations

from kb.claim_evidence_runtime import _drop_unsupported_uncited_claims


HITS = [
    {'text': 'Self2Self uses Bernoulli sampling.', 'meta': {'source_name': 'Self2Self'}},
    {'text': 'Noisier2Noise uses a known noise distribution.', 'meta': {'source_name': 'Noisier2Noise'}},
]


def test_removed_heading_keeps_only_its_unique_source_boundary():
    answer = '**Noisier2Noise (reports 99% accuracy)**\nIt uses a known noise distribution [2].'
    text, dropped = _drop_unsupported_uncited_claims(answer, answer_hits=HITS)
    assert text == '## Noisier2Noise\nIt uses a known noise distribution [2].'
    assert dropped and '99%' in dropped[0]


def test_boundary_does_not_grant_support_to_following_unsupported_claim():
    text, dropped = _drop_unsupported_uncited_claims(
        '**Noisier2Noise (reports 99% accuracy)**\nIt reports 98% accuracy.', answer_hits=HITS,
    )
    assert text == '## Noisier2Noise'
    assert len(dropped) == 2


def test_ambiguous_source_does_not_create_a_boundary():
    text, dropped = _drop_unsupported_uncited_claims(
        '**Self2Self and Noisier2Noise report 99% accuracy**', answer_hits=HITS,
    )
    assert not text and dropped


def test_fenced_heading_is_not_reinterpreted():
    answer = '```\n**Noisier2Noise (reports 99% accuracy)**\n```'
    assert _drop_unsupported_uncited_claims(answer, answer_hits=HITS) == (answer, [])
