from __future__ import annotations

import json

import pytest

from kb.converter.post_processing import postprocess_markdown
from kb.converter.prose_fidelity import notation_review, repair_prose_fidelity
from kb.converter.quality_repair import repair_markdown_text, write_conversion_quality_result


@pytest.mark.parametrize("source", [
    "The N2N, N2S, N2V, P2P and B2B baselines use a common loss.",
    "Department of Engineering, Cambridge CB2 1TN, UK.",
    "At iteration m-1 and step s-1, evaluate K-1 neighbors.",
    "Use m−1 when s−1 is the index, and select 10 K-1 neighbors.",
    "Our models compare N2S and N2N on oxide films.",
    "A score of 10-4 was recorded, followed by rounds 10-5 and 10-6.",
])
def test_ambiguous_notation_is_preserved_by_conversion_and_repair(source):
    md = "<!-- kb_page: 15 -->\n\n" + source
    assert repair_prose_fidelity(md) == (md, False)
    fresh = postprocess_markdown(md)
    assert source in fresh and fresh.count("<!-- kb_page: 15 -->") == 1


def test_original_chemical_and_measured_tokens_keep_page_boundaries_and_are_idempotent():
    md = (
        "<!-- kb_page: 7 -->\n\nH2O, CO2 and MoS2. A flux of 4 × 10+6 counts s-1.\n"
        "<!-- kb_page: 8 -->\n\nWe measured 2.5 W m-2 K-1 and 92 A cm−2 in Si3N4 films.\n"
        "A constant of 3 × $10^{-4}$ cm-2 s-1 was recorded under N2 gas."
    )
    events = []
    result, changed = repair_prose_fidelity(md, notation_events=events)
    assert changed
    for atom in ["H_{2}O", "CO_{2}", "MoS_{2}", "Si_{3}N_{4}", "N_{2}"]:
        assert r"$\mathrm{" + atom + "}$" in result
    assert result.count(r"$\mathrm{cm}^{-2}$") == result.count(r"$\mathrm{s}^{-1}$") == 2
    assert r"$\mathrm{m}^{-2}$ $\mathrm{K}^{-1}$" in result
    assert "counts " + r"$\mathrm{s}^{-1}$" in result
    assert {(it["raw"], it["page"]) for it in events} >= {("MoS2", 7), ("Si3N4", 8)}
    assert [line for line in result.splitlines() if "kb_page" in line] == [
        "<!-- kb_page: 7 -->", "<!-- kb_page: 8 -->",
    ]
    assert repair_prose_fidelity(result) == (result, False)


def test_inline_math_fences_paths_references_and_links_are_opaque():
    raw = (
        "Read $MoS2$ and \x60Si3N4\x60 at https://site/CO2 and [H2O](./H2O).\n"
        "CO2.pdf, notes/H2O.csv, CO2@example.com and 10.1234/MoS2.\n"
        "~~~\nMoS2\n~~~\n$$\nH2O\n$$\n"
        "## References\nCO2 and 4 counts s-1."
    )
    events = []
    assert repair_prose_fidelity(raw, notation_events=events) == (raw, False)
    assert not events


def test_quality_sidecar_keeps_only_accepted_page_local_token_examples(tmp_path):
    path = tmp_path / "output.md"
    md = "<!-- kb_page: 1 -->\n\nWe compare N2N with B2B in this model and detect MoS2."
    events = []
    output = postprocess_markdown(md, notation_events=events)
    path.write_text(output, encoding="utf-8")
    report = write_conversion_quality_result(
        path, auto_repair_result={"notation_review": events}, allow_source_pdf_inference=False,
    )
    saved = json.loads((tmp_path / "conversion_quality_result.json").read_text(encoding="utf-8"))
    assert report["notation_review"] == saved["notation_review"]
    samples = {item["raw"]: item for item in saved["notation_review"]}
    assert samples["N2N"]["decision"] == "preserved"
    assert samples["MoS2"]["display"] == r"$\mathrm{MoS_{2}}$"
    assert samples["MoS2"]["page"] == 1
    assert notation_review(output.replace("kb_page: 1", "kb_page: 2"), events) == []
    repair = repair_markdown_text(path, md, issue_codes=["prose_fidelity"])
    assert repair["notation_review"] == saved["notation_review"]
