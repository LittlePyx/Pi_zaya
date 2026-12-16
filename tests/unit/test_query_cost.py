"""A faster common path must preserve acronym boundaries, evidence terms and negations."""
from __future__ import annotations

import re

import pytest

from kb.acronym_glossary import extract_acronym_pairs_from_text
from kb import evidence_questions as eq
from kb import evidence_term_mapping as hints
from kb.render_computation_cache import with_render_computation_cache
from kb.waived_data_requirements import _waived_categories


@pytest.mark.parametrize("separator", ["", "\n\t", "   ", "\u2002", " " * 1200])
def test_phrase_lookup_keeps_the_whole_preceding_token_and_its_boundary(separator):
    acronym = "AB" + separator + "(Alpha Beta)"
    assert extract_acronym_pairs_from_text(acronym) == [("AB", "Alpha Beta")]
    for prefix in ("X", "-", "A12345678901234", "2-", "X---"):
        assert not extract_acronym_pairs_from_text(prefix + acronym)
    assert extract_acronym_pairs_from_text("中文" + acronym + " (AB)") == [("AB", "Alpha Beta")]
    assert extract_acronym_pairs_from_text("AB (Alpha Beta) CD (Carbon Dioxide)") == [
        ("AB", "Alpha Beta"), ("CD", "Carbon Dioxide"),
    ]


def test_no_han_branch_preserves_mixed_alternatives_and_aliases(monkeypatch):
    examples = [
        "the i.i.d. model and held-out coordinates", "image-loop", "part-based", "BM25",
        "λ = 40 and iid", "盲点和不变性", "光学，时间戳 token, 3DGS 本身", "ＭＳＥ Σ 3D",
    ]
    examples.extend(token for pattern, _ in hints._CJK_EVIDENCE_HINTS
                    for token in re.findall(r"[A-Za-z]{3,}(?:-[A-Za-z]+)?", pattern))
    assert 0 < len(hints._NON_HAN_HINTS) < len(hints._COMPILED_CJK_EVIDENCE_HINTS)
    before = [hints.evidence_alignment_tokens(x) for x in examples]
    with monkeypatch.context() as patch:
        patch.setattr(hints, "_NON_HAN_HINTS", hints._COMPILED_CJK_EVIDENCE_HINTS)
        hints._alignment_token_snapshot.cache_clear()
        assert before == [hints.evidence_alignment_tokens(x) for x in examples]
    hints._alignment_token_snapshot.cache_clear()


@pytest.mark.parametrize(("sentence", "expected"), [
    ("Clean images are not needed.", {"clean"}),
    ("Clean images are needed, but paired noisy images are not necessary.", {"noisy_pairs"}),
    ("Neither clean images nor paired noisy images are required.", {"clean", "noisy_pairs"}),
    ("No clean images required", {"clean"}),
    ("The method does not need clean labels.", {"clean"}),
    ("无需干净图像。", {"clean"}),
    ("The clean images that were used in the study were paired.", set()),
])
def test_passive_waiver_prefilter_keeps_active_and_negative_forms(sentence, expected):
    assert _waived_categories(sentence) == expected


def test_excerpt_token_reuse_is_immutable_exact_and_scoped_to_one_answer(monkeypatch):
    calls = []
    original = eq._words

    def counted(text):
        calls.append(text)
        return original(text)

    monkeypatch.setattr(eq, "_words", counted)

    @with_render_computation_cache
    def compute():
        text = "The first observation was 0.51."
        frozen = eq.excerpt_words(text)
        assert isinstance(frozen, tuple)
        assert eq.excerpt_words(text) is frozen
        assert eq.excerpt_words(text + " Correction") != frozen
        assert tuple(original(text)) == frozen

    compute()
    compute()
    assert len(calls) == 4 and calls[:2] == calls[2:]
