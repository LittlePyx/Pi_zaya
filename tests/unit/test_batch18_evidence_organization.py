from __future__ import annotations

import json
from pathlib import Path

from kb.chat_store import ChatStore
from kb.evidence_matrix import MATRIX_CELL_FIELDS, evidence_matrix_csv, evidence_matrix_json
from kb.evidence_organization_insights import (
    annotate_evidence_matrix_record,
    build_research_brief_stance_summary,
    collect_paper_backlinks,
    excerpt_sha1_fingerprint,
    extract_cell_unit_conversions,
)
from kb.research_brief_lineage import matrix_contract_fingerprint


def test_unit_conversions_preserve_raw_values_and_keep_matrix_lineage_fingerprint_intact() -> None:
    conversions = extract_cell_unit_conversions(
        "Acquisition latency is 0.033 s at 20 kHz DMD rate, 532 nm laser, 30 fps, sampling ratio 0.0625"
    )
    by_dim = {c["dimension"]: c["canonical"] for c in conversions}
    assert by_dim["time"] == "33 ms"
    assert "20000 Hz" in by_dim["frequency"]
    assert by_dim["length"] == "0.532 μm"
    assert "33.33 ms/frame" in by_dim["frame_rate"]

    raw_matrix = {
        "id": "m-1",
        "title": "SPI Matrix",
        "revision": 1,
        "quality_status": "verified",
        "rows": [
            {
                "id": "r-1",
                "paper": "SciRep-2018-Real-Time-SPI.pdf",
                "source_name": "SciRep-2018-Real-Time-SPI.en.md",
                "source_path": "db/SciRep-2018-Real-Time-SPI/SciRep-2018-Real-Time-SPI.en.md",
                "notes": "",
                "cells": {
                    field: {
                        "value": "Reconstructs 128x128 video at 30 fps (0.033 s) under 532 nm illumination."
                        if field == "key_result"
                        else f"{field} text",
                        "support_status": "grounded",
                        "evidence_ids": ["ev-1"],
                    }
                    for field in MATRIX_CELL_FIELDS
                },
            }
        ],
        "evidence": [
            {
                "id": "ev-1",
                "source_name": "SciRep-2018-Real-Time-SPI.en.md",
                "source_path": "db/SciRep-2018-Real-Time-SPI/SciRep-2018-Real-Time-SPI.en.md",
                "field": "key_result",
                "page_start": 4,
                "heading_path": "Results / Real-time video",
                "evidence_quote": "Our deep autoencoder reconstructs 128x128 video at 30 fps (0.033 s).",
            }
        ],
        "source_items": [],
        "comparison_audits": [],
    }
    fp_before = matrix_contract_fingerprint(raw_matrix)
    annotated = annotate_evidence_matrix_record(raw_matrix)
    fp_after = matrix_contract_fingerprint(annotated)
    assert fp_before == fp_after
    assert annotated["rows"][0]["cells"]["key_result"]["value"].startswith("Reconstructs 128x128")
    row_units = annotated["unit_conversions_by_row"]["r-1"]["key_result"]
    assert any(u["canonical"] == "33 ms" for u in row_units)
    expected_sha1 = excerpt_sha1_fingerprint(
        "Our deep autoencoder reconstructs 128x128 video at 30 fps (0.033 s)."
    )
    assert annotated["evidence_sha1_by_id"]["ev-1"] == expected_sha1

    csv_text = evidence_matrix_csv(raw_matrix).decode("utf-8-sig")
    assert "SciRep-2018-Real-Time-SPI.pdf" in csv_text
    assert "p.4" in csv_text
    assert expected_sha1 in csv_text
    assert "33 ms" in csv_text

    json_payload = json.loads(evidence_matrix_json(raw_matrix).decode("utf-8"))
    assert json_payload["schema"] == "pi_zaya.evidence_matrix_audit.v1"
    ev_item = json_payload["rows"][0]["cells"]["key_result"]["evidence"][0]
    assert ev_item["source_pdf"] == "SciRep-2018-Real-Time-SPI.pdf"
    assert ev_item["page_start"] == 4
    assert ev_item["excerpt_sha1"] == expected_sha1


def test_research_brief_stance_summary_groups_consensus_conditions_and_divergences() -> None:
    brief = {
        "id": "b-1",
        "title": "SPI Brief",
        "content_markdown": (
            "- 两篇综述一致将深度学习单像素成像划分为数据驱动与物理模型驱动范式 [1, 2]。\n"
            "- 在极低采样率条件下，Fourier 单像素成像鲁棒性较高，而在高速二值 DMD 调制下 Hadamard 更具刷新率优势 [2]。\n"
            "- 动态场景 Bear 上 SCIGS 的 PSNR (30.44 dB) 显著优于 SCINeRF (26.57 dB) [3]。\n"
        ),
        "evidence": [
            {
                "citation_number": 1,
                "source_path": "db/LPR-2025/LPR-2025.en.md",
                "page_start": 2,
                "heading_path": "4.1 Strategy",
                "evidence_quote": "Categorized into data-driven and model-driven strategies.",
            },
            {
                "citation_number": 2,
                "source_path": "db/OE-2017/OE-2017.en.md",
                "page_start": 8,
                "heading_path": "4. Conclusion",
                "evidence_quote": "Fourier SPI is efficient at low sampling ratios whereas Hadamard suits binary DMDs.",
            },
            {
                "citation_number": 3,
                "source_path": "db/ICIP-2025-SCIGS/ICIP-2025-SCIGS.en.md",
                "page_start": 6,
                "heading_path": "Table 2",
                "evidence_quote": "Bear PSNR: SCIGS 30.44 vs SCINeRF 26.57.",
            },
        ],
    }
    matrix = {
        "comparison_audits": [
            {
                "status": "not_comparable",
                "mode": "ranking",
                "left_source_name": "LPR-2025.en.md",
                "right_source_name": "ICIP-2025-SCIGS.en.md",
                "metric": "PSNR",
                "conclusion": "Static and dynamic datasets are not directly comparable without protocol alignment.",
                "reasons": ["dataset_mismatch"],
            }
        ]
    }
    summary = build_research_brief_stance_summary(brief, source_matrix=matrix)
    assert len(summary["consensus"]) >= 1
    assert any("一致" in item["text"] for item in summary["consensus"])
    assert len(summary["conditional_differences"]) >= 2
    assert len(summary["direct_divergences"]) >= 1
    assert summary["direct_divergences"][0]["sources"][0]["source_pdf"] == "ICIP-2025-SCIGS.pdf"


def test_collect_paper_backlinks_finds_notes_and_matrices_across_pdf_and_md_paths(tmp_path: Path) -> None:
    store = ChatStore(tmp_path / "chat.sqlite3")
    proj_id = store.create_project("SPI Comparison Project")
    note = store.create_research_note(
        title="Hadamard vs Fourier DMD Notes",
        content_markdown="DMD binary modulation reaches 20 kHz.",
        project_id=proj_id,
        source_state={
            "links": [
                {
                    "source_path": "db/OE-2017-Hadamard/OE-2017-Hadamard.en.md",
                    "source_name": "OE-2017-Hadamard.en.md",
                    "page_start": 3,
                    "heading_path": "2.2 Basis patterns generation",
                    "evidence_quote": "DMD binary refresh reaches 20,000 patterns per second.",
                }
            ]
        },
    )
    assert note is not None
    mat = store.create_evidence_matrix(
        project_id=proj_id,
        title="Basis Comparison Matrix",
        objective="Compare HSI and FSI",
        rows=[
            {
                "id": "r1",
                "paper": "OE-2017-Hadamard",
                "source_path": "db/OE-2017-Hadamard/OE-2017-Hadamard.en.md",
                "cells": {},
            }
        ],
        evidence=[
            {
                "id": "ev1",
                "source_path": "db/OE-2017-Hadamard/OE-2017-Hadamard.en.md",
                "field": "metric",
                "page_start": 7,
                "heading_path": "3. Experiments",
                "evidence_quote": "RMSE measured at 2% sampling ratio.",
            }
        ],
        quality_status="verified",
    )
    assert mat is not None

    backlinks = collect_paper_backlinks(store, source_path="pdfs/OE-2017-Hadamard.pdf")
    assert backlinks["total_count"] == 2
    assert backlinks["source_pdf"] == "OE-2017-Hadamard.pdf"
    assert backlinks["notes"][0]["pages"] == [3]
    assert backlinks["matrices"][0]["pages"] == [7]


def test_subpanel_extraction_visual_tags_feedback_and_incremental_semantic_window_skip(tmp_path: Path) -> None:
    from kb.e5_small_embedding_runtime import E5ParentWindow
    from kb.figure_subpanels_and_visual_tags import (
        extract_pdf_page_subpanels,
        lookup_visual_figure_hits_for_query,
        record_visual_figure_tags,
    )
    from kb.library_dual_anchor import enrich_library_hits_with_complementary_passages
    from kb.local_semantic_window_index import LocalSemanticWindowIndexStore
    from kb.store import save_docs_index, write_doc_chunks

    # 1. Subpanel extraction from caption + fake PDF page words
    class _FakeRect:
        width = 600.0
        height = 800.0

    class _FakePdfPage:
        rect = _FakeRect()

        def get_text(self, mode: str = "words"):
            assert mode == "words"
            return [
                (45.0, 120.0, 62.0, 134.0, "(a)", 0, 0, 0),
                (310.0, 120.0, 327.0, 134.0, "(b)", 1, 0, 0),
                (45.0, 400.0, 62.0, 414.0, "(c)", 2, 0, 0),
            ]

    caption = (
        "Fig. 2. System overview: (a) Optical DMD illumination path; "
        "(b) PSNR versus sampling ratio curves; (c) Real-time SPAD detector timing."
    )
    panels = extract_pdf_page_subpanels(_FakePdfPage(), caption)
    assert [p["label"] for p in panels] == ["a", "b", "c"]
    assert "DMD" in panels[0]["description"]
    assert 0.0 <= panels[1]["box"]["x"] < 1.0

    # 2. Visual figure tags persistence & retrieval feedback into dual-anchor hits
    db_dir = tmp_path / "db"
    paper_dir = db_dir / "LSA-2025-SPI"
    paper_dir.mkdir(parents=True, exist_ok=True)
    md_file = paper_dir / "LSA-2025-SPI.en.md"
    md_file.write_text("<!-- kb_page: 1 -->\n# Introduction\nSingle-pixel imaging overview.\n", encoding="utf-8")

    record_visual_figure_tags(
        db_dir,
        source_path=str(md_file),
        figure_num=2,
        figure_label="Fig. 2",
        page=4,
        caption=caption,
        analysis="Panel (a) shows the DMD optical path and laser; Panel (b) plots PSNR vs sampling ratio.",
    )
    matched_figs = lookup_visual_figure_hits_for_query(
        db_dir,
        prompt="图 2 子图 (b) 的横轴采样率与 PSNR 曲线展示了什么？",
    )
    assert len(matched_figs) == 1
    assert matched_figs[0]["figure_num"] == 2

    enriched = enrich_library_hits_with_complementary_passages(
        [
            {
                "text": "Single-pixel imaging overview.",
                "score": 5.0,
                "meta": {"source_path": str(md_file), "page_start": 1},
            }
        ],
        prompt="图 2 子图 (b) 的采样率与 PSNR 曲线展示了什么？",
    )
    assert enriched[0]["meta"].get("visual_tag_matched") is True
    assert "Fig. 2" in enriched[0]["text"]

    # 3. Incremental optional local semantic window index skips build_windows tokenization on unchanged docs
    sem_db = tmp_path / "sem_db"
    for doc_id, text in (("doc_a", "alpha unchanged text"), ("doc_b", "beta unchanged long text")):
        write_doc_chunks(sem_db, doc_id, [{"text": text, "meta": {"source_path": f"{doc_id}.pdf", "evidence_ready": True}}])
    save_docs_index(
        sem_db,
        {
            "doc_a": {"doc_id": "doc_a", "path": "doc_a.md", "num_chunks": 1, "index_status": "ready"},
            "doc_b": {"doc_id": "doc_b", "path": "doc_b.md", "num_chunks": 1, "index_status": "ready"},
        },
    )

    class _CountingExecutor:
        def __init__(self) -> None:
            self.tokenized_ids: list[str] = []
            self.embedded_ids: list[str] = []

        def build_windows(self, chunks, *, should_cancel=lambda: False):
            out = []
            for pos, ch in enumerate(chunks):
                self.tokenized_ids.append(str(ch["id"]))
                cnt = 2 if "long" in str(ch.get("text") or "") else 1
                for ord_idx in range(cnt):
                    out.append(E5ParentWindow(str(ch["id"]), pos, ord_idx, (0, 10, 2)))
            return out

        def embed_windows(self, windows, *, should_cancel=lambda: False, on_progress=lambda _p: None):
            vecs = []
            for w in windows:
                self.embedded_ids.append(w.parent_id)
                v = [0.0] * 384
                v[w.parent_position % 4] = 1.0
                vecs.append(tuple(v))
            return vecs

    idx_store = LocalSemanticWindowIndexStore(sem_db)
    ex1 = _CountingExecutor()
    idx_store.build(ex1)  # type: ignore[arg-type]
    assert sorted(ex1.tokenized_ids) == ["doc_a:0", "doc_b:0"]

    # Modify ONLY doc_a; doc_b must skip BOTH build_windows tokenization AND embed_windows!
    write_doc_chunks(sem_db, "doc_a", [{"text": "alpha updated text", "meta": {"source_path": "doc_a.pdf", "evidence_ready": True}}])
    ex2 = _CountingExecutor()
    res2 = idx_store.build(ex2)  # type: ignore[arg-type]
    assert ex2.tokenized_ids == ["doc_a:0"]
    assert ex2.embedded_ids == ["doc_a:0"]
    assert res2.reused_parent_count == 1 and res2.reused_window_count == 2


def test_isolate_history_for_active_scope_strips_out_of_scope_prior_paper_metrics() -> None:
    from kb.followup_and_unit_policy import isolate_history_for_active_scope

    hist = [
        {"id": 101, "role": "user", "content": "SCINeRF 在 Cozy2room 的 PSNR 是多少？"},
        {"id": 102, "role": "assistant", "content": "SCINeRF 在 Cozy2room 上达到 33.23 dB [1]。"},
        {"id": 103, "role": "user", "content": "现在看 OE-2017 这篇论文的 DMD 刷新率是多少？"},
        {"id": 104, "role": "assistant", "content": "DMD 二值刷新率约为 20,000 Hz [1]。"},
    ]
    refs_by_user = {
        101: {
            "hits": [
                {"meta": {"source_path": "db/CVPR-2024-SCINeRF/CVPR-2024-SCINeRF.en.md"}},
            ]
        },
        103: {
            "hits": [
                {"meta": {"source_path": "db/OE-2017-Hadamard/OE-2017-Hadamard.en.md"}},
            ]
        },
    }
    isolated = isolate_history_for_active_scope(
        hist,
        active_scope_sources=["pdfs/OE-2017-Hadamard.pdf"],
        message_refs_by_user_id=refs_by_user,
    )
    assert [m["id"] for m in isolated] == [103, 104]
    assert all("33.23" not in m["content"] for m in isolated)


