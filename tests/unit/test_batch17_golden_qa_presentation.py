from __future__ import annotations

import json
from pathlib import Path

from api.reference_local_source_meta import load_local_source_citation_meta
from kb.agent.research_run import build_evidence_matrix
from kb.citation_plan import build_citation_plan
from kb.in_library_citation_graph import build_in_library_citation_graph, clear_citation_graph_cache
from kb.library_dual_anchor import enrich_library_hits_with_complementary_passages
from kb.library_store import LibraryStore


def test_multitaper_synthesis_citation_budget_does_not_collapse_to_single_slot() -> None:
    hits = [
        {"text": "Data-driven, model-driven, and hybrid-driven SPI strategies.", "meta": {"source_path": "db/LPR-2025.en.md"}},
        {"text": "Comprehensive physical degradation model for SPI.", "meta": {"source_path": "db/LSA-2025.en.md"}},
        {"text": "Deep learning for real-time single-pixel video reconstruction.", "meta": {"source_path": "db/SciRep-2018.en.md"}},
        {"text": "Dual-scale transformer for large-scale single-pixel imaging.", "meta": {"source_path": "db/CVPR-2024.en.md"}},
    ]
    plan = build_citation_plan(
        prompt=(
            "站在领域演进与系统落地的高度，基于深度学习的单像素成像通常划分为哪几类技术范式"
            "（如数据驱动、物理模型驱动或混合驱动）？它们在仿真到真实退化泛化、照明失配以及高分辨率实时重建上"
            "仍面临哪些核心瓶颈？请结合库内多篇文献给出有据可查的归纳。"
        ),
        answer_hits=hits,
    )
    assert plan["intent"] == "comparison"
    assert plan["budget"]["system_a"] == 4
    distinct_sources = {str(s.get("source_path") or "") for s in (plan.get("slots") or [])}
    assert len(distinct_sources) == 4


def test_evidence_matrix_sanitizes_md_names_degenerate_labels_and_separates_facets() -> None:
    hits = [
        {
            "text": "Table 2.",
            "meta": {
                "source_path": "db/ICIP-2025-SCIGS.en.md",
                "heading_path": "4. Experiments / 4.2 Result",
            },
        },
        {
            "text": (
                "[Source passage 1: Methods] ![Figure 2](./assets/fig2.png) "
                "We propose SCIGS, an explicit 3D Gaussian Splatting framework with pose embeddings. "
                "Experiments show SCIGS achieves 35.12 dB PSNR on Tanabata and outperforms SCINeRF. "
                "However, a remaining limitation is reduced detail on textureless scenes."
            ),
            "meta": {
                "source_path": "db/ICIP-2025-SCIGS.en.md",
                "heading_path": "3. Method",
            },
        },
        {
            "text": "We introduce SCINeRF to jointly optimize neural radiance fields during SCI capture.",
            "meta": {
                "source_path": "db/CVPR-2024-SCINeRF.en.md",
                "heading_path": "1. Introduction",
            },
        },
    ]
    rows = build_evidence_matrix(hits=hits, verification_status="grounded")
    assert len(rows) == 2
    first = rows[0]
    assert first.paper == "ICIP-2025-SCIGS.pdf"
    assert not first.paper.endswith(".en.md")
    assert "Source passage" not in first.method
    assert "![" not in first.method
    assert first.method != "Table 2."
    assert first.key_result != first.method
    assert "35.12 dB" in first.key_result
    assert "limitation" in first.limitation.lower()

    second = rows[1]
    assert second.paper == "CVPR-2024-SCINeRF.pdf"
    assert second.limitation == ""


def test_local_source_citation_meta_rejects_polluted_crossref_cache_and_uses_library_db(tmp_path: Path) -> None:
    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True)
    pdf_path = tmp_path / "pdfs" / "LSA-2025-Comprehensive compensation of...for robust single-pixel imaging.pdf"
    pdf_path.parent.mkdir(parents=True)
    pdf_path.write_bytes(b"%PDF-1.4\n")

    lib_store = LibraryStore(tmp_path / "library.sqlite3")
    lib_store.upsert(
        "sha-lsa-2025",
        pdf_path,
        citation_meta={
            "title": "Comprehensive compensation of real-world degradations for robust single-pixel imaging",
            "authors": "Liu Z, Yang B, Zhang Y, et al",
            "venue": "Light Science & Applications",
            "year": "2025",
            "doi": "10.1038/s41377-025-02021-7",
            "journal_if": 23.4,
            "journal_quartile": "Q1",
        },
    )

    md_path = db_dir / "LSA-2025" / "LSA-2025-Comprehensive compensation of...for robust single-pixel imaging.en.md"
    (db_dir / "references_index.json").write_text(
        json.dumps(
            {
                "docs": {
                    str(md_path).lower(): {
                        "path": str(md_path),
                        "name": md_path.name,
                        "source_doi": "10.1038/s41377-025-02021-7",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    # Simulate a polluted bibliography cache entry stored under the journal DOI
    (db_dir / "crossref_cache.json").write_text(
        json.dumps(
            {
                "doi": {
                    "10.1038/s41377-025-02021-7": {
                        "title": "struction networks for single-pixel imaging",
                        "authors": "struction networks. In Proceedings of the IEEE/CVF Conference. Nashville, TN, USA: IEEE",
                        "venue": "Nashville, TN, USA: IEEE",
                        "year": "2025",
                        "doi": "10.1038/s41377-025-02021-7",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    resolved = load_local_source_citation_meta(str(md_path), db_dir=db_dir)
    assert resolved["venue"] == "Light Science & Applications"
    assert resolved["authors"] == "Liu Z, Yang B, Zhang Y, et al"
    assert "Nashville" not in json.dumps(resolved)


def test_citation_graph_rejects_polluted_doi_and_recovers_raw_verbatim_title(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    md_dir = tmp_path / "mds"
    db_dir = tmp_path / "db"
    pdf_dir.mkdir()
    md_dir.mkdir()
    db_dir.mkdir()

    p_scinerf = pdf_dir / "CVPR-2024-SCINeRF.pdf"
    p_scigs = pdf_dir / "ICIP-2025-SCIGS.pdf"
    p_scinerf.write_bytes(b"%PDF-1.4\n")
    p_scigs.write_bytes(b"%PDF-1.4\n")

    d_scigs = md_dir / "ICIP-2025-SCIGS"
    d_scigs.mkdir()
    md_scigs = d_scigs / "ICIP-2025-SCIGS.en.md"
    md_scigs.write_text(
        "<!-- kb_page: 1 -->\n# 1. Introduction\n"
        "Compressed sensing [3] laid early foundations.\n"
        "<!-- kb_page: 2 -->\n# 2. Related Work\n"
        "Camera-free methods such as SCINeRF [14] optimize NeRF parameters and camera poses.\n",
        encoding="utf-8",
    )

    lib_store = LibraryStore(tmp_path / "library.sqlite3")
    lib_store.upsert(
        "sha-scinerf-2024",
        p_scinerf,
        citation_meta={
            "title": "SCINeRF: Neural Radiance Fields from a Snapshot Compressive Image",
            "year": "2024",
            "venue": "CVPR",
            "doi": "10.1109/cvpr52733.2024.01003",
        },
    )
    lib_store.upsert(
        "sha-scigs-2025",
        p_scigs,
        citation_meta={
            "title": "SCIGS: 3D Gaussians Splatting from a Snapshot Compressive Image",
            "year": "2025",
            "venue": "ICIP",
            "doi": "10.1109/icip.2025.1",
        },
    )

    (db_dir / "references_index.json").write_text(
        json.dumps(
            {
                "docs": {
                    "scigs": {
                        "path": str(md_scigs),
                        "name": md_scigs.name,
                        "refs": {
                            "3": {
                                "num": 3,
                                "raw": "[3] E. Candes and T. Tao. Robust uncertainty principles. IEEE Trans. Inf. Theory, 2006.",
                                "doi": "10.1109/cvpr52733.2024.01003",
                                "title": "Robust uncertainty principles",
                                "year": "2006",
                            },
                            "14": {
                                "num": 14,
                                "raw": (
                                    "[14] Yunhao Li, Xiaodong Wang, Xin Yuan, Peidong Liu. "
                                    "Scinerf: Neural radiance fields from a snapshot compressive image. In CVPR, 2024."
                                ),
                                "doi": "10.1109/TPAMI.2021.3099035",
                                "title": "Plug-and-Play Algorithms for Video Snapshot Compressive Imaging",
                                "year": "2024",
                            },
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    clear_citation_graph_cache()
    graph = build_in_library_citation_graph(
        lib_store=lib_store,
        db_dir=db_dir,
        pdf_dir=pdf_dir,
        md_dir=md_dir,
    )
    assert len(graph["edges"]) == 1
    edge = graph["edges"][0]
    assert edge["ref_num"] == 14
    assert edge["citing_page"] == 2
    assert "SCINeRF [14]" in edge["citing_snippet"]


def test_whole_table_atomic_packing_beginner_promotion_and_exp_conclusion_routing(tmp_path: Path) -> None:
    paper_md = tmp_path / "OE-2017-Comparison.en.md"
    paper_md.write_text(
        "<!-- kb_page: 3 -->\n# 2. Comparison of theory\n"
        "Hadamard basis patterns are binary black-and-white patterns well suited for high-speed DMD modulation in single-pixel imaging.\n\n"
        "<!-- kb_page: 6 -->\n# 3. Experiments\n"
        "**Table 1.** Quantitative PSNR and SSIM across scenes including Average.\n\n"
        "| Method | Cozy2room | Tanabata | Average |\n"
        "| --- | --- | --- | --- |\n"
        "| SCINeRF | 33.23 | 33.61 | 33.42 |\n"
        "| SCIGS | 33.78 | 35.12 | 34.45 |\n\n"
        "**Table 2.** Quantitative comparisons on dynamic scenes.\n\n"
        "| Method | Bear | Roundabout |\n"
        "| --- | --- | --- |\n"
        "| EfficientSCI | 28.41 | 27.15 |\n"
        "| SCINeRF | 25.10 | 24.08 |\n"
        "| SCIGS | 31.02 | 29.88 |\n\n"
        "<!-- kb_page: 9 -->\n# 4. Conclusion\n"
        "Experimental comparisons demonstrate that Fourier single-pixel imaging is more efficient and robust at very low sampling ratios, "
        "whereas Hadamard single-pixel imaging achieves higher binary refresh efficiency when high-speed DMD modulation is available.\n",
        encoding="utf-8",
    )

    # 1. Partial table_metric hit packs the complete parent table including the Average column
    tbl_hits = [
        {
            "text": "Table 1. Cozy2room: SCIGS = 33.78; SCINeRF = 33.23.",
            "score": 8.0,
            "meta": {
                "source_path": str(paper_md),
                "structured_kind": "table_metric",
                "table_number": 1,
            },
        }
    ]
    packed_tbl = enrich_library_hits_with_complementary_passages(
        tbl_hits,
        prompt="对比 Table 1 中 Cozy2room、Tanabata、Average 与 Table 2 中 Bear 动态场景的 PSNR 数值分别是多少？",
    )
    assert packed_tbl[0]["meta"].get("whole_table_packed") is True
    assert "| Average |" in packed_tbl[0]["text"]
    assert "34.45" in packed_tbl[0]["text"]
    assert "| Bear |" in packed_tbl[0]["text"]
    assert "31.02" in packed_tbl[0]["text"]

    # 2. Theory hit on an experimental-conclusion prompt bundles the Section 4 Conclusion passage
    theory_hits = [
        {
            "text": "Hadamard basis patterns are binary black-and-white patterns well suited for high-speed DMD modulation in single-pixel imaging.",
            "score": 7.0,
            "meta": {
                "source_path": str(paper_md),
                "heading_path": "2. Comparison of theory",
            },
        }
    ]
    bundled_exp = enrich_library_hits_with_complementary_passages(
        theory_hits,
        prompt="刚才那篇对比论文里，实验结论在什么条件下更推荐用 Fourier，什么条件下更推荐用 Hadamard？",
    )
    passages = bundled_exp[0]["meta"].get("source_passages") or []
    assert len(passages) == 2
    assert any("Conclusion" in str(p.get("heading_path") or "") for p in passages)

    # 3. Beginner overview query promotes Review / Principles paper ahead of an Ablation Study chunk
    raw_beginner_hits = [
        {
            "text": "Ablation study of dual-scale attention block.",
            "score": 6.1,
            "meta": {
                "source_path": "db/CVPR-2024-Dual-Scale-Transformer.en.md",
                "heading_path": "4. Experiment / 4.4. Ablation Study",
            },
        },
        {
            "text": "Single-pixel imaging uses structured illumination and a single-point detector.",
            "score": 5.9,
            "meta": {
                "source_path": "db/NatPhoton-2019-Principles and prospects for single-pixel imaging.en.md",
                "heading_path": "Introduction",
            },
        },
    ]
    promoted = enrich_library_hits_with_complementary_passages(
        raw_beginner_hits,
        prompt="我是刚接触单像素成像的初学者，请通俗解释什么是单像素成像？",
    )
    assert "NatPhoton-2019" in promoted[0]["meta"]["source_path"]


def test_multi_paper_synthesis_prevents_single_paper_support_and_bundle_monopoly() -> None:
    prompt = (
        "站在领域演进与系统落地的高度，基于深度学习的单像素成像通常划分为哪几类技术范式"
        "（如数据驱动、物理模型驱动或混合驱动）？它们在仿真到真实退化泛化以及高分辨率实时重建上"
        "仍面临哪些核心瓶颈？请结合库内多篇文献给出有据可查的归纳。"
    )
    lpr_path = "db/LPR-2025-Advances and Challenges of Single-Pixel Imaging Based on Deep Learning.en.md"
    lsa_path = "db/LSA-2025-Generalizing single-pixel imaging in real-world degradations.en.md"
    scirep_path = "db/SciRep-2018-High-speed real-time single-pixel video.en.md"
    cvpr_path = "db/CVPR-2024-Dual-Scale Transformer for Large-Scale Single-Pixel Imaging.en.md"

    support_slots = [
        {
            "source_path": lpr_path,
            "heading_path": "Abstract",
            "evidence_quote": "Deep learning SPI strategies are categorized into data-driven, model-driven, and hybrid-driven paradigms.",
        },
        {
            "source_path": lpr_path,
            "heading_path": "4.1. Strategy",
            "evidence_quote": "Model-driven networks integrate physical forward operators with deep priors.",
        },
        {
            "source_path": lpr_path,
            "heading_path": "5. Challenges",
            "evidence_quote": "High-resolution real-time SPI requires thousands of patterns, increasing acquisition latency.",
        },
    ]
    answer_hits = [
        {
            "text": "Deep learning SPI strategies are categorized into data-driven, model-driven, and hybrid-driven paradigms.",
            "meta": {
                "source_path": lpr_path,
                "heading_path": "Abstract",
                "same_source_evidence_bundle": True,
                "source_passages": [
                    {
                        "heading_path": "Abstract",
                        "text": "Deep learning SPI strategies are categorized into data-driven, model-driven, and hybrid-driven paradigms.",
                    },
                    {
                        "heading_path": "5. Challenges",
                        "text": "High-resolution real-time SPI requires thousands of patterns, increasing acquisition latency.",
                    },
                ],
            },
        },
        {
            "text": "A comprehensive physical degradation model guides deep-blind training for real-world SPI generalization.",
            "meta": {
                "source_path": lsa_path,
                "heading_path": "Introduction",
            },
        },
        {
            "text": "End-to-end deep convolutional autoencoder reconstructs real-time 128x128 single-pixel video at 30 Hz.",
            "meta": {
                "source_path": scirep_path,
                "heading_path": "Results",
            },
        },
        {
            "text": "Dual-scale transformer enables large-scale 512x512 single-pixel reconstruction under memory constraints.",
            "meta": {
                "source_path": cvpr_path,
                "heading_path": "Method",
            },
        },
    ]

    plan = build_citation_plan(
        prompt=prompt,
        support_slots=support_slots,
        answer_hits=answer_hits,
    )
    slots = [s for s in plan["slots"] if s.get("preferred_system") == "system_a"]
    planned_sources = {s["source_path"] for s in slots}
    planned_hits = sorted({hit for s in slots for hit in (s.get("candidate_hits") or [])})
    assert len(planned_sources) == 4
    assert planned_hits == [1, 2, 3, 4]
