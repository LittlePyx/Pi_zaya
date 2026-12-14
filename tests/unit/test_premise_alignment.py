from __future__ import annotations

import pytest

from kb.agent import verify_answer_citations
from kb.claim_polarity_guard import build_false_premise_guard_block, claim_polarity_conflicts, explicit_operation_conflict
from kb.evidence_precision import counterexample
from kb.rag import build_messages
from kb.retrieval_terms import read_terms, save_terms


def hit(text, **meta):
    return {"text": text, "meta": {"source_path": "atlas.en.md", **meta}}


ASK = "为什么系统 A 采用主动相移？"
POS = "System A uses active phase shifting to calibrate its detector."
NEG = "System A operates without active phase shifting."
OTHER = "System B operates without active phase shifting."


@pytest.mark.parametrize("sentences", [
    [OTHER], [POS, OTHER], [OTHER, POS], [POS, NEG], [NEG, POS], [NEG + " " + POS],
    [OTHER + " " + POS], ["The system operates without active phase shifting."],
    ["System A operates without passive phase shifting."],
    ["System A operates without active phase shifting under low light."],
    ["System A operates without active phase shifting at 850 nm."],
    ["System A may operate without active phase shifting."],
    ["System A operates without active phase shifting during training."],
    ["System A operates without active phase shifting in the dark."],
    ["Method A operates without active phase shifting."],
    ["System A uses a camera while system B operates without active phase shifting."],
])
def test_disputed_unbound_or_conditional_premises_cannot_override_answer(sentences):
    rows = [hit(text) for text in sentences]
    assert counterexample(ASK, rows) == ""
    assert build_false_premise_guard_block(ASK, rows) == ""


def test_refutation_respects_canonical_number_and_citation_window():
    rows = [hit(OTHER), hit(NEG)]
    assert not counterexample(ASK, rows, {1})
    assert NEG + "” [2]" in counterexample(ASK, rows)
    assert "[2] " + NEG in build_false_premise_guard_block(ASK, rows)
    assert not counterexample(ASK, [hit(NEG, evidence_ready=False)])
    assert not counterexample(ASK, [hit(NEG, citation_plan_evidence_quote=POS)])
    assert not counterexample(ASK, [hit(NEG, local_evidence_excerpt=POS)])
    assert not counterexample(ASK, [hit("System A was tested.", parent_context_passage=NEG)])
    assert not counterexample("为什么系统 A 在低光下采用主动相移？", [hit(NEG)])


def test_alignment_applies_to_operation_and_direction_in_both_languages():
    assert explicit_operation_conflict("系统 A 采用主动相移", NEG)
    assert not explicit_operation_conflict("系统 A 采用主动相移", OTHER)
    assert not explicit_operation_conflict("系统 A 采用主动相移", NEG.replace("active", "passive"))
    assert not claim_polarity_conflicts("方法 A 提高了空间分辨率", "Method B reduces spatial resolution.")
    assert not counterexample("为什么本文方法提高了空间分辨率？", [hit("The baseline method reduces spatial resolution.")])
    assert not counterexample("为何方法 A 提高了空间分辨率？", [hit("Method B reduces spatial resolution.")])
    assert "[1]" in counterexample("为何方法 A 提高了空间分辨率？", [hit("Method A reduces spatial resolution.")])
    assert not counterexample("Why does method A increase frame rate?", [hit("Method B reduces frame rate.")])


def test_glossary_is_literal_and_bound_to_the_requested_library(tmp_path, monkeypatch):
    db = tmp_path / "active"
    other_db = tmp_path / "unrelated"
    monkeypatch.setenv("KB_DB_DIR", str(other_db))
    save_terms(db, [["FWHM", r"width at \lambda"], ["淬灭电路", "quenching circuit"]], read_terms(db)["revision"])
    rows = [hit("The system operates without a quenching circuit.")]
    prompt = "为什么该系统使用淬灭电路？"
    assert not counterexample(prompt, rows)
    assert "[1]" in counterexample(prompt, rows, db_dir=db)
    assert "[前提核查提示]" in build_messages(prompt, [], rows, db_dir=db)[-1]["content"]
    assert "[前提核查提示]" not in build_messages(prompt, [], rows, db_dir=other_db)[-1]["content"]
    report = verify_answer_citations("该系统采用淬灭电路 [1]。", rows, db_dir=db)
    assert report.claims[0]["unsupported_reason"] == "claim_polarity_mismatch"
    claim = "The imaging system records the pulse duration [1]."
    unrelated = [hit("An imaging system records the pulse duration of the signal.")]
    assert verify_answer_citations(claim, unrelated, db_dir=db).claims == verify_answer_citations(claim, unrelated).claims
