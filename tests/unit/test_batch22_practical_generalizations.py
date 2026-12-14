from __future__ import annotations

import fitz

from kb import evidence_precision as evidence
from kb.agent import verify_answer_citations
from kb.claim_polarity_guard import (
    build_false_premise_guard_block,
    claim_polarity_conflicts,
    explicit_operation_conflict,
)
from kb.converter.post_processing import postprocess_markdown
from kb.converter.prose_fidelity import repair_prose_fidelity
from kb.multi_evidence_retrieval import search_hits_with_fallback, split_subquestions
from kb.pdf_duplicates import inspect_duplicates
from kb.rag import build_messages
from kb.retrieval_terms import local_contextual_term_queries, local_term_queries, read_terms, save_terms
from kb.retriever import BM25Retriever


def test_subquestion_fanout_recovers_chunk_missed_by_combined_window(tmp_path) -> None:
    from kb.agent.runner import run_research_agent
    from kb.agent.tools import retrieve_evidence
    from kb.store import save_docs_index, write_doc_chunks

    q = ("How fast is the optical illumination pattern projection using a digital micromirror device "
         "for snapshot photometry? What is the detector jitter?")
    assert len(split_subquestions(q)) == 2

    def row(cid, text):
        return {"id": cid, "text": text, "meta": {"source_path": "a.md", "chunk_id": cid,
                                                 "page_start": 6, "page_end": 6}}

    chunks = [row(str(i), "The optical illumination pattern projection using a digital micromirror device "
                  f"for snapshot photometry is run at {700+i} Hz.") for i in range(48)]
    chunks.append(row("goal", "The detector jitter was observed to be 42 ps during the characterization "
                     "procedure and remained stable throughout the measurement."))
    # Common background keeps the repeated terms discriminative under BM25's IDF.
    chunks.extend(row(str(i + 1000), "Unlike neural networks and regression methods, attention blocks "
                      f"benefit from the properties of our dataset. See index {1200+i}.") for i in range(600))
    retriever = BM25Retriever(chunks)
    raw = [hit["id"] for hit in retriever.search(q, top_k=len(chunks))]
    assert raw.index("goal") + 1 > 36
    hits, scores, *_ = search_hits_with_fallback(q, retriever, 6, None, allow_translate=False)
    assert "goal" in [h["id"] for h in hits[:6]]
    assert scores == [float(h["score"]) for h in hits]
    write_doc_chunks(tmp_path, "a", chunks)
    save_docs_index(tmp_path, {"a": {"path": "a.md", "num_chunks": len(chunks), "index_status": "ready"}})
    for paths in (None, ["a.md"]):
        result = retrieve_evidence(q, db_dir=tmp_path, top_k=6, source_paths=paths)
        assert "goal" in [item["meta"]["chunk_id"] for item in result["hits"]]
        assert result["scores"] == [item["score"] for item in result["hits"]]
        turn = run_research_agent(
            q, db_dir=tmp_path, settings=None, top_k=6, temperature=0.0, external_supplement_mode="disabled",
            query_scope="current_paper" if paths else "library", current_source_path="a.md" if paths else "",
        )
        assert "42 ps" in turn["answer"]
        assert "goal" in [item["meta"]["chunk_id"] for item in turn["hits"]]


def test_contextual_term_queries_keep_anchor_context_without_breaking_bare_lookup(tmp_path) -> None:
    save_terms(
        tmp_path,
        [["时间抖动", "timing jitter", "TJ"], ["主动相移", "active phase shifting"]],
        read_terms(tmp_path)["revision"],
    )
    assert local_term_queries(tmp_path, "如何测量时间抖动？") == ["timing jitter", "TJ"]
    assert local_contextual_term_queries(tmp_path, "如何测量时间抖动？") == []

    ctx_variants = local_contextual_term_queries(tmp_path, "SPAD 探测器在弱光下的时间抖动受什么限制？")
    assert any("SPAD" in v and "timing jitter" in v and "弱光" in v for v in ctx_variants)


def test_supplement_hits_supports_scoped_single_paper_publisher_moesm_and_multichunk_notes(
    monkeypatch, tmp_path
) -> None:
    main = {
        "text": "Calibration details are provided in Supplementary Note 2 and Fig. S4.",
        "meta": {"source_path": "mds/s41377-025-02021-7.en.md", "page_start": 3},
    }
    si_path = "mds/41377_2025_2021_MOESM1_ESM.en.md"
    rows = [
        {
            "text": "Part 1: Interferometric phase drift calibration equations.",
            "meta": {"source_path": si_path, "heading_path": "Supplementary Note 2", "page_start": 2, "chunk_index": 0},
        },
        {
            "text": "Part 2: Thermal stability verification over 12 hours.",
            "meta": {"source_path": si_path, "heading_path": "Supplementary Note 2", "page_start": 3, "chunk_index": 1},
        },
        {
            "text": "Fig. S4. Measured DMD diffraction efficiency curve.",
            "meta": {"source_path": si_path, "heading_path": "Supplementary Figures", "page_start": 5, "chunk_index": 2},
        },
        {
            "text": "Supplementary Note 2. Unrelated paper.",
            "meta": {"source_path": "mds/other_paper_SI.en.md", "heading_path": "Supplementary Note 2", "page_start": 1},
        },
    ]
    monkeypatch.setattr(evidence, "get_cached_corpus_chunks", lambda _: rows)

    # Strict default allowlist stays unchanged
    assert evidence.supplement_hits([main], tmp_path, ["mds/s41377-025-02021-7.en.md"]) == [main]

    # Single-paper scoped companion mode links uniquely matched MOESM SI and picks lead chunk of multi-chunk Note 2
    linked = evidence.supplement_hits(
        [main],
        tmp_path,
        ["mds/s41377-025-02021-7.en.md"],
        allow_scoped_companion=True,
    )
    assert len(linked) == 3
    assert linked[1]["text"].startswith("Part 1:")
    assert linked[2]["text"].startswith("Fig. S4.")
    assert all(h["meta"].get("supplementary_link") is True for h in linked[1:])


def test_generalized_chemical_formulas_unit_exponents_and_postprocess_pipeline() -> None:
    raw = (
        "<!-- kb_page: 1 -->\n"
        "# Results\n"
        "We grew MoS2, LiNbO3, MAPbI3 and Si3N4 films under N2 gas at 2.5 × 10+6 Pa "
        "with a carrier flux of 1.2 × 10-4 cm-2 s-1.\n"
        "Baselines BM25, FP16, INT8, ResNet50, H264, L1 and S2 remained unchanged."
    )
    repaired, changed = repair_prose_fidelity(raw)
    assert changed
    for expected in (
        r"$\mathrm{MoS_{2}}$",
        r"$\mathrm{LiNbO_{3}}$",
        r"$\mathrm{MAPbI_{3}}$",
        r"$\mathrm{Si_{3}N_{4}}$",
        r"$\mathrm{N_{2}}$ gas",
        r"$10^{6}$",
        r"$10^{-4}$",
        r"$\mathrm{cm}^{-2}$",
        r"$\mathrm{s}^{-1}$",
    ):
        assert expected in repaired
    for untouched in ("BM25", "FP16", "INT8", "ResNet50", "H264", "L1", "S2"):
        assert untouched in repaired

    # Also runs automatically during fresh PDF postprocess_markdown
    fresh = postprocess_markdown(raw)
    assert r"$\mathrm{LiNbO_{3}}$" in fresh and r"$\mathrm{cm}^{-2}$" in fresh


def test_fuzzy_pdf_duplicates_and_persistent_signal_cache(tmp_path) -> None:
    def make_pdf(path, meta_title, page_text):
        with fitz.open() as doc:
            if meta_title:
                doc.set_metadata({"title": meta_title})
            page = doc.new_page()
            page.insert_textbox((20, 20, 540, 700), page_text)
            doc.save(path)
        return path

    arxiv_pdf = make_pdf(
        tmp_path / "arxiv_v1.pdf",
        "",
        "arXiv:2501.12345v1\nSCIGS: 3D Gaussians Splatting from a Snapshot Compressive Image\n"
        "Abstract\nWe propose an explicit 3D Gaussian representation reconstructed directly from a single snapshot "
        "compressive image using camera pose refinement and high-frequency filtering for dynamic scenes.",
    )
    journal_pdf = make_pdf(
        tmp_path / "published.pdf",
        "",
        "Research Article\nOptics Express\nSCIGS: 3D Gaussian Splatting for Snapshot Compressive Images\n"
        "Abstract\n© 2025 Optica. We propose an explicit 3D Gaussian representation reconstructed from a single snapshot "
        "compressive image using camera pose refinement and high-frequency filtering in dynamic scenes.",
    )

    records = [{"path": str(arxiv_pdf), "citation_meta": {}}]
    res1 = inspect_duplicates(journal_pdf, tmp_path, records)
    assert res1["possible_duplicates"] == [{"name": "arxiv_v1.pdf", "signals": ["title", "paragraph"]}]
    assert (tmp_path / ".kb_pdf_intake_signals.json").is_file()

    # Second run hits persistent disk cache even after clearing in-memory LRU
    from kb.pdf_duplicates import _signals

    _signals.cache_clear()
    res2 = inspect_duplicates(journal_pdf, tmp_path, records)
    assert res2["possible_duplicates"] == [{"name": "arxiv_v1.pdf", "signals": ["title", "paragraph"]}]
    assert _signals.cache_info().currsize == 1  # only journal_pdf opened; arxiv_pdf read from disk cache!


def test_cross_lingual_false_premise_rag_guard_and_glossary_driven_polarity_review(tmp_path, monkeypatch) -> None:
    save_terms(
        tmp_path,
        [["主动相移", "active phase shifting"], ["淬灭电路", "quenching circuit"]],
        read_terms(tmp_path)["revision"],
    )
    monkeypatch.setenv("KB_DB_DIR", str(tmp_path))

    hits = [
        {
            "text": "Our single-pixel holography system operates without active phase shifting.",
            "meta": {"source_path": "sph.en.md", "page_start": 4, "page_end": 4},
        }
    ]
    # 1. User's custom glossary drives cross-lingual polarity verification
    assert explicit_operation_conflict("该全息系统采用主动相移", hits[0]["text"], db_dir=tmp_path)
    report = verify_answer_citations("该全息系统采用主动相移 [1]。", hits)
    assert report.claims[0]["supported"] is False
    assert report.claims[0]["unsupported_reason"] == "claim_polarity_mismatch"

    # 2. Inline acronym in passage ("digital micromirror device (DMD)") aligns claim using "DMD"
    acr_passage = "The digital micromirror device (DMD) reduces acquisition latency."
    assert claim_polarity_conflicts("The DMD increases acquisition latency [1].", acr_passage)

    # 3. Cross-lingual counterexample & RAG prompt premise guard
    question = "为什么该系统采用主动相移？"
    ce = evidence.counterexample(question, hits, db_dir=tmp_path)
    assert "without active phase shifting" in ce and "[1]" in ce

    guard = build_false_premise_guard_block(question, hits, db_dir=tmp_path)
    assert "[前提核查提示]" in guard and "[1]" in guard
    msgs = build_messages(question, [], hits)
    assert "[前提核查提示]" in msgs[-1]["content"]
