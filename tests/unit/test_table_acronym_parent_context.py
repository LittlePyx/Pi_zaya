from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from kb.acronym_glossary import (
    build_corpus_acronym_glossary,
    expand_query_with_acronym_glossary,
    extract_acronym_pairs_from_text,
)
from kb.chunking import chunk_markdown
from kb.library_dual_anchor import enrich_library_hits_with_complementary_passages
from kb.product_query_policy import search_hits_with_fallback
from kb.retriever import BM25Retriever


def test_zero_shot_acronym_extraction_and_bidirectional_retrieval() -> None:
    prose = (
        "We introduce Fluorescence Lifetime Imaging Microscopy (FLIM) and "
        "SS-OCT (Swept-Source Optical Coherence Tomography) for label-free tissue imaging "
        "(see Fig. 2 and Section 3)."
    )
    pairs = dict((a.lower(), p) for a, p in extract_acronym_pairs_from_text(prose))
    assert "flim" in pairs
    assert pairs["flim"].lower() == "fluorescence lifetime imaging microscopy"
    assert "ss-oct" in pairs
    assert "swept-source optical coherence tomography" in pairs["ss-oct"].lower()

    # Chunk 0 defines the acronym; Chunk 1 only uses the full phrase without the acronym!
    chunks = [
        {
            "id": "bio:0",
            "text": "Fluorescence Lifetime Imaging Microscopy (FLIM) is introduced in Section 1.",
            "meta": {"source_path": "bio.md", "evidence_ready": True},
        },
        {
            "id": "bio:1",
            "text": (
                "In deep brain slices, fluorescence lifetime imaging microscopy eliminates "
                "concentration-dependent intensity artifacts and reduces photobleaching."
            ),
            "meta": {"source_path": "bio.md", "evidence_ready": True},
        },
    ]
    retriever = BM25Retriever(chunks)
    glossary = build_corpus_acronym_glossary(chunks)
    expanded = expand_query_with_acronym_glossary("How does FLIM reduce photobleaching?", glossary)
    assert any("fluorescence lifetime imaging microscopy" in item.lower() for item in expanded)

    settings = SimpleNamespace(api_key=None, query_expansion_enabled=False)
    hits, _scores, _used_q, _used_trans, variants = search_hits_with_fallback(
        "How does FLIM reduce photobleaching?",
        retriever,
        top_k=2,
        settings=settings,
    )
    assert any("fluorescence lifetime imaging microscopy" in v.lower() for v in variants)
    assert hits[0]["id"] == "bio:1"


def test_below_table_caption_custom_headers_and_oversized_table_header_repetition() -> None:
    md = "\n".join(
        [
            "# Optical Characterization",
            "<!-- kb_page: 4 -->",
            "| Modality | Excitation Wavelength | Photobleaching Rate | Axial Depth |",
            "| --- | --- | --- | --- |",
            "| Confocal | 488 nm | 14.2 %/min | 65 um |",
            "| QCLFM | 810 nm | 1.1 %/min | 420 um |",
            "",
            "**Table 3.** Live-tissue excitation and photobleaching summary.",
        ]
    )
    chunks = chunk_markdown(md, source_path="optics.md", overlap=0)
    rows = [c for c in chunks if c["meta"].get("structured_kind") == "table_row"]
    assert len(rows) == 2
    qclfm_row = next(c for c in rows if c["meta"]["table_row_label"] == "QCLFM")
    assert qclfm_row["meta"]["table_number"] == 3
    assert "Photobleaching Rate" in qclfm_row["meta"]["table_headers"]
    assert "Table 3" in qclfm_row["text"]

    # Add distractor prose mentioning QCLFM so custom column header + row boost is tested
    chunks.append(
        {
            "id": "distractor",
            "text": "QCLFM is discussed qualitatively in the introduction of this optical paper.",
            "meta": {"source_path": "optics.md", "evidence_ready": True},
        }
    )
    hits = BM25Retriever(chunks).search("What is the photobleaching rate of QCLFM?", top_k=2)
    assert hits[0]["meta"].get("structured_kind") == "table_row"
    assert hits[0]["meta"].get("table_row_label") == "QCLFM"

    # Oversized raw Markdown table (> chunk_size) repeats 2-line column headers in every slice
    big_rows = [f"| Sample-{i:02d} | {500 + i} nm | {0.5 + i * 0.1:.1f} mW |" for i in range(25)]
    big_table_md = "\n".join(
        [
            "# Appendix Table",
            "| SampleID | EmissionPeak | LaserPower |",
            "| --- | --- | --- |",
            *big_rows,
        ]
    )
    split_chunks = [
        c
        for c in chunk_markdown(big_table_md, source_path="big.md", chunk_size=360, overlap=0)
        if not c["meta"].get("structured_kind")
    ]
    assert len(split_chunks) >= 2
    for raw_chunk in split_chunks:
        assert "| SampleID | EmissionPeak | LaserPower |" in raw_chunk["text"]


def test_parent_child_context_aggregation_preserves_child_locator(tmp_path: Path) -> None:
    md_path = tmp_path / "Microscopy-2026.en.md"
    md_path.write_text(
        "\n".join(
            [
                "<!-- kb_page: 3 -->",
                "# Interferometric Microscopy",
                "## Experimental Setup",
                (
                    "We illuminate the sample using a continuous-wave 488 nm diode laser coupled "
                    "into a 1.49 NA oil-immersion objective with a 50:50 beam splitter."
                ),
                "",
                "Under this configuration, the lateral resolution reaches 118 nm inside live HeLa cells.",
                "",
                "$$ I(r) = |E_s(r) + E_r(r)|^2 $$",
                "",
                "where E_s(r) denotes the back-scattered sample field and E_r(r) denotes the reference field.",
            ]
        ),
        encoding="utf-8",
    )

    child_hit = {
        "score": 8.5,
        "text": "Under this configuration, the lateral resolution reaches 118 nm inside live HeLa cells.",
        "meta": {
            "source_path": str(md_path),
            "heading_path": "Interferometric Microscopy / Experimental Setup",
            "page_start": 3,
            "page_end": 3,
        },
    }
    enriched = enrich_library_hits_with_complementary_passages(
        [child_hit],
        prompt="What lateral resolution is achieved in live HeLa cells?",
    )
    assert len(enriched) == 1
    meta = enriched[0]["meta"]
    assert meta.get("parent_child_context_bundled") is True
    snippets = meta.get("ref_show_snippets") or []
    assert len(snippets) == 2
    assert "118 nm" in snippets[0]
    assert "488 nm diode laser" in snippets[1]
