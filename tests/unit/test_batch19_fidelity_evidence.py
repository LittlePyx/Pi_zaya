from __future__ import annotations

from kb import evidence_precision as evidence
from kb.agent.verifier import verify_answer_citations
from kb.chunking import chunk_markdown
from kb.converter.prose_fidelity import repair_prose_fidelity
from kb.converter.quality_repair import repair_markdown_text


def test_boundary_and_repair_contract(tmp_path):
    md = "<!-- kb_page: 1 -->\nFirst paragraph.\n\nThe optical device recon-\n\n<!-- kb_page: 2 -->\n\nstructs the signal.\n\nNext paragraph."
    result = repair_markdown_text(tmp_path / "x.md", md, issue_codes=["prose_fidelity"])
    repaired = result["repaired_text"]
    assert "repair_prose_fidelity" in result["applied"]
    assert "recon-\n<!-- kb_page: 2 -->\nstructs" in repaired
    rows = chunk_markdown(repaired, "x.md")
    assert [r["text"] for r in rows] == ["First paragraph.", "The optical device reconstructs the signal.", "Next paragraph."]
    assert [(r["meta"]["page_start"], r["meta"]["page_end"]) for r in rows] == [(1, 1), (1, 2), (2, 2)]
    for barrier in ("# Results", "| a | b |", "![image](a.png)", "Fig. 1"):
        other = md.replace("structs the signal.", barrier)
        assert repair_prose_fidelity(other) == (other, False)


def test_notation_and_headings_idempotent():
    md = "## Intensity (a.u.)\n### Grant No. 123456\n## Page 2 of 7\n## Results\nCO2, CsPbBr3, 13C NMR and 3 × 10-4 M."
    protected = "\nScore 10-4. $CO2$ and https://x/CO2\n~~~\nCO2\n~~~\n## References\nCO2"
    out, changed = repair_prose_fidelity(md + protected)
    assert changed and out.endswith(protected)
    assert out.startswith("Intensity (a.u.)\nGrant No. 123456\nPage 2 of 7\n## Results")
    for token in ("CO_{2}", "CsPbBr_{3}", "^{13}", "10^{-4}"):
        assert token in out
    assert repair_prose_fidelity(out) == (out, False)


def hit(text, path="Optics.en.md"):
    return {"text": text, "meta": {"source_path": path, "page_start": 3}}


def test_supplement_scope_and_ambiguity(monkeypatch, tmp_path):
    main = hit("See Supplementary Note 2 and Fig. S3.")
    partner = hit("Supplementary Note 2. Calibration.", "Optics-SI.en.md")
    rows = [hit("Note 20.", "Optics-supp.md"), hit("Note 2", "Unrelated-SI.md"), partner]
    monkeypatch.setattr(evidence, "get_cached_corpus_chunks", lambda _: rows)
    assert evidence.supplement_hits([main], tmp_path, ["Optics.en.md"]) == [main]
    result = evidence.supplement_hits([main], tmp_path)
    assert len(result) == 2 and result[1]["meta"]["source_path"] == "Optics-SI.en.md"
    assert "supplementary_link" not in partner["meta"]
    rows.append(hit("Note 2.", "Optics-Supplementary.md"))
    assert evidence.supplement_hits([main], tmp_path) == [main]


def test_quote_and_synthesis():
    text = "The optical camera measures spectral intensity"
    hits = [hit(text), hit("Spectral intensity requires optical calibration.", "Other.md")]
    report = verify_answer_citations(text + " [1].", hits)
    evidence.annotate_claims(report.claims, hits)
    assert report.claims[0]["granularity"] == "verbatim"
    matches = [{"citation_index": 1}, {"citation_index": 2}]
    assert evidence.claim_granularity("Spectral intensity is measured [1]", hits, matches[:1]) == "paraphrase"
    assert evidence.claim_granularity("Both measure optical intensity [1][2]", hits, matches) == "synthesis"


def test_premise_requires_full_proposition_and_canonical_index():
    question = "Why does the camera require calibration?"
    text = "The camera does not require calibration."
    hits = [hit("Other results."), hit(text)]
    assert text + "” [2]" in evidence.counterexample(question, hits)
    assert not evidence.counterexample(question, hits, {1})
    assert "[1]" in evidence.counterexample("Why is the detector linear?", [hit("The detector is not linear.")])
    assert not evidence.counterexample(question, [hit(text + " The camera requires calibration.")])
    assert not evidence.counterexample(question, [hit(text[:-1] + " under low light.")])
    assert not evidence.counterexample("为什么该系统没有采用相同的标定？", [hit("该系统采用不同的标定。")])
    assert not evidence.counterexample("Does the camera require calibration?", hits)
    assert "[1]" in evidence.counterexample("为什么该系统需要额外标定？", [hit("该系统不需要额外标定。")])


def test_local_pdf_versions_are_hints(tmp_path):
    import fitz

    from kb.pdf_duplicates import inspect_duplicates

    def make(path, title, doi):
        with fitz.open() as doc:
            doc.set_metadata({"title": title})
            page = doc.new_page()
            page.insert_textbox((20, 20, 540, 640), doi + "\nAbstract\n" + "A distinctive first sentence. " * 10)
            doc.save(path)
        return path

    old = make(tmp_path / "preprint.pdf", "Imaging under varying conditions", "arXiv:123")
    new = make(tmp_path / "new.pdf", "Imaging under varying conditions", "doi:10.1234/example")
    hints = inspect_duplicates(new, tmp_path, [{"path": old, "citation_meta": {"doi": "10.1234/EXAMPLE"}}])
    assert hints["possible_duplicates"] == [{"name": old.name, "signals": ["DOI", "title", "paragraph"]}]
    assert old.exists() and new.exists()


def test_provider_hints_do_not_echo_credentials():
    from kb.generation_settings import provider_diagnostic

    for error, clue in (("timeout", "超时"), ("insufficient_quota", "额度"), ("429", "限流"), ("Network error", "网络")):
        hint = provider_diagnostic(error + " private-token", True)
        assert clue in hint and "private-token" not in hint


def test_counterexample_survives_final_citation_gate():
    from kb.task_runtime import _finalize_generation_answer

    question = "Why does the camera require calibration?"
    response = _finalize_generation_answer(
        "The camera requires calibration [1].", prompt=question, prompt_for_user=question,
        answer_hits=[hit("The camera does not require calibration.")], db_dir=None,
        locked_citation_source=None, answer_intent="general", answer_depth="normal",
        answer_output_mode="normal", paper_guide_mode=False, paper_guide_contract_enabled=False,
        paper_guide_prompt_family="", paper_guide_special_focus_block="", paper_guide_focus_source_path="",
        paper_guide_direct_source_path="", paper_guide_bound_source_path="", paper_guide_candidate_refs_by_source={},
        paper_guide_support_slots=[], paper_guide_evidence_cards=[],
    )
    assert "The camera does not require calibration.” [1]" in response["answer"]
