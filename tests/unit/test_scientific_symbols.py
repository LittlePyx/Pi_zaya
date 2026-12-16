from __future__ import annotations

from copy import deepcopy

import pytest

from kb.agent.local_passage import local_evidence_quote, prepare_local_passages
from kb.retriever import BM25Retriever
from kb.scientific_symbols import requested_symbols, symbol_occurrences


_QUERY = "How does the positive bias alter ΔPout for the fixed power model?"
_MENTION = "For the same calibration, ∆$P_{out}$ < 0.18 mW under the stated conditions."
_DISTRACTOR = "A positive bias in the weather model affects forecasts at high altitudes."


def _hit(text, n=0, **info):
    return dict(id=str(n), text=text, meta=dict(source_path="study.md", page_start=n + 1, page_end=n + 1) | info)


@pytest.mark.parametrize("value", [
    "ΔPout", "∆Pout", r"\Delta P_{out}", r"$\Delta P_{\rm out}$", r"∆$P_{\mathrm{out}}$",
    r"$\Delta\,P_{\text{out}}$", "ΔP_out", "Δ P_{out}", "ΔPout的变化量", "温度对ΔPout的影响",
])
def test_increment_forms_are_equivalent_without_changing_the_original(value):
    target, = requested_symbols(_QUERY)
    symbol, offset = next(symbol_occurrences(value))
    assert symbol == target and value[offset:].startswith(("Δ", "∆", "\\Delta"))


@pytest.mark.parametrize("value", [
    "δPout", "Pout", "P_out", "Δpout", "ΔPOut", "ΔPouter", "ΔP_out2", r"ΔP_{out}^2",
    r"ΔP^{out}", "ΔP_{out}_{old}", r"\delta P_{out}", "RΔPout", "func_ΔPout", "ΔP_outcome",
    r"\DeltaP_{out}", "ΔP_{out}x", "Δ P o ut", "ΔP_{ou}t", "ΔPout’", "ΔPout²",
])
def test_different_quantities_powers_and_partial_identifiers_are_distinct(value):
    target, = requested_symbols(_QUERY)
    assert target not in {symbol for symbol, _ in symbol_occurrences(value)}


def test_only_an_explicit_symbol_activates_lookup():
    assert not requested_symbols("What about Power, Pout or mean power?")
    assert not requested_symbols("show results\nQUERY SCOPE: ΔPout")
    assert not requested_symbols("How many devices use HTTP_SERVER and X86_64?")
    assert len(requested_symbols("ΔPout vs ΔP_out and δPout")) == 2
    p, = requested_symbols(r"$P_{\rm out}$")
    assert p != requested_symbols(_QUERY)[0]
    assert p == requested_symbols("P_out")[0]
    assert p not in {s for s, _ in symbol_occurrences("ΔP_out + δP_out")}


@pytest.mark.parametrize("size", [16, 610])
def test_rare_symbol_competes_in_the_existing_index_with_an_exact_source_sentence(size):
    rows = [_hit(_DISTRACTOR + " " + _MENTION)]
    rows += [_hit(_DISTRACTOR.replace("weather", f"weather {i}"), i) for i in range(1, size)]
    rows.append(_hit("ΔPout "*6, size, evidence_ready=False))
    saved = deepcopy(rows)
    index = BM25Retriever(rows)
    for query in (_QUERY, "ΔPout", "ΔP_out", r"\Delta P_{\rm out}"):
        hits = index.search(query, top_k=6)
        assert hits and hits[0]["id"] == "0" and all(h["id"] != str(size) for h in hits)
        shown = prepare_local_passages(hits, query, [], [])
        assert local_evidence_quote(shown[0]) == _MENTION
    assert rows == saved


def test_an_ordinary_word_still_uses_the_original_term_frequencies():
    rows = [_hit(s, i) for i, s in enumerate([_MENTION, _DISTRACTOR, "First", "Second", "Third"])]
    retriever = BM25Retriever(rows)
    expected = retriever._bm25.get_scores(["calibration"])
    hits = retriever.search("calibration")
    assert hits[0]["id"] == "0" and hits[0]["score"] == expected[0]


def test_choose_complete_symbol_sentences_and_keep_their_actual_citation_numbers():
    from kb.agent.tools import _extract_readable_evidence_sentence, _fallback_grounded_answer
    from api.local_evidence_render import _bound_bullet, build_local_evidence_system_a_plan

    long = ("The positive bias in ΔP_out is sensitive to the fixed power model, "
            + "especially near the edge of the positive interval, " * 6 + "unless the detector saturates.")
    rows = [_hit(_MENTION), _hit(_DISTRACTOR, 1, source_path="other.md"),
            _hit("with positive ΔPout for the fixed power model is ambiguous. " + long, 2),
            _hit("The second run found ΔPout above 3 mW under a wider range of conditions.", 3),
            _hit("Additional attenuation lowered ΔPout beyond the expected range at all settings.", 4)]
    hits = prepare_local_passages(rows, _QUERY, [], [])
    assert 340 < len(long) < 480 and local_evidence_quote(hits[2]) == long
    assert _extract_readable_evidence_sentence(hits[2]) == long
    assert not _extract_readable_evidence_sentence(hits[2], max_chars=100)
    answer = _fallback_grounded_answer(_QUERY, hits, agent_notes={"research_run": {"query_scope": "library"}})
    assert long in answer and "[2]." not in answer and "[5]." in answer and "weather" not in answer
    numbered, plan, paths = build_local_evidence_system_a_plan(hits)
    line, = [s for s in answer.splitlines() if s.endswith("[3].")]
    assert _bound_bullet(line, 3, numbered[2], plan["slots"][2], paths[2])
    assert not _bound_bullet(line.replace("unless", "if"), 3, numbered[2], plan["slots"][2], paths[2])
    cut = dict(numbered[2], text="This continues an earlier statement, " + long)
    assert not _bound_bullet(line, 3, cut, plan["slots"][2], paths[2])
    basket = _fallback_grounded_answer(_QUERY, hits, agent_notes={"research_run": {"query_scope": "basket"}})
    assert "weather" in basket and "[2]." in basket
