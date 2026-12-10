from __future__ import annotations

import json
from pathlib import Path

from kb.evidence_matrix import _parse_objective_column_focus, build_project_evidence_matrix
from kb.research_brief import _matrix_generation_prompt


def test_evidence_matrix_extracts_optical_setup_and_challenges_heading(tmp_path: Path) -> None:
    db_dir = tmp_path / "db"
    chunks_dir = db_dir / "chunks"
    chunks_dir.mkdir(parents=True)
    paper_dir = db_dir / "Optics-2025-Adaptive-SPI"
    paper_dir.mkdir(parents=True)
    md_path = paper_dir / "Optics-2025-Adaptive-SPI.en.md"
    md_path.write_text("# Adaptive SPI\n", encoding="utf-8")

    doc_id = "doc_optics2025"
    (db_dir / "docs.json").write_text(
        json.dumps({doc_id: {"path": str(md_path), "sha1": "abc", "num_chunks": 4}}),
        encoding="utf-8",
    )
    chunk_rows = [
        {
            "id": "c1",
            "doc_id": doc_id,
            "text": "We propose a hybrid-driven reconstruction framework that combines adaptive basis modulation with physics priors.",
            "meta": {"source_path": str(md_path), "heading_path": "Method", "page_start": 2},
        },
        {
            "id": "c2",
            "doc_id": doc_id,
            "text": "The target scene was flood-illuminated by a pulsed source and imaged onto a micromirror modulator before reaching an avalanche photodiode.",
            "meta": {"source_path": str(md_path), "heading_path": "Materials and Methods / Experimental setup", "page_start": 4},
        },
        {
            "id": "c3",
            "doc_id": doc_id,
            "text": "Our adaptive framework achieves a PSNR of 31.4 dB and SSIM of 0.91 at 6.25% sampling ratio, outperforming uniform scanning.",
            "meta": {"source_path": str(md_path), "heading_path": "Results", "page_start": 5},
        },
        {
            "id": "c4",
            "doc_id": doc_id,
            "text": "Despite rapid progress, dynamic outdoor scenes remain challenging due to motion blur and high computational cost.",
            "meta": {"source_path": str(md_path), "heading_path": "5. Challenges and Perspectives", "page_start": 7},
        },
    ]
    (chunks_dir / f"{doc_id}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in chunk_rows),
        encoding="utf-8",
    )

    rows, evidence, _ = build_project_evidence_matrix(
        [
            {
                "key": "k1",
                "title": "Optics-2025-Adaptive-SPI",
                "sourceName": "Optics-2025-Adaptive-SPI.pdf",
                "sourcePath": str(md_path),
                "shelfItemKind": "citation",
                "citationRoute": "system_a",
            }
        ],
        objective="对比光学实验装置与主要挑战",
        db_dir=db_dir,
    )
    assert len(rows) == 1
    cells = rows[0]["cells"]
    assert cells["dataset_or_experiment"]["support_status"] == "grounded"
    assert "flood-illuminated" in cells["dataset_or_experiment"]["value"]
    assert cells["limitation"]["support_status"] == "grounded"
    assert "challenging" in cells["limitation"]["value"]
    assert len(evidence) >= 4


def test_matrix_generation_prompt_uses_chinese_section_headings_for_zh_prompt() -> None:
    zh_prompt = _matrix_generation_prompt(
        "请生成一份对比单像素成像方法与指标的研究简报",
        [{"citation": 1, "source_name": "OE-2017", "field": "method", "evidence": "Hadamard versus Fourier"}],
    )
    assert "核心结论; 方法与实验条件对比; 定量证据; 分歧或适用边界" in zh_prompt

    en_prompt = _matrix_generation_prompt(
        "Generate an evidence brief comparing single-pixel imaging methods",
        [{"citation": 1, "source_name": "OE-2017", "field": "method", "evidence": "Hadamard versus Fourier"}],
    )
    assert "Executive findings; Methods and experimental comparison" in en_prompt


def test_parse_objective_column_focus_steers_per_column_extraction(tmp_path: Path) -> None:
    clean_obj, focus = _parse_objective_column_focus(
        "对比两套装置\n[维度焦点 | dataset_or_experiment: 1550 nm InGaAs | limitation: phototoxicity]"
    )
    assert clean_obj == "对比两套装置"
    assert focus["dataset_or_experiment"] == "1550 nm InGaAs"
    assert focus["limitation"] == "phototoxicity"

    md_path = tmp_path / "SWIR-SPI.en.md"
    md_path.write_text("# SWIR SPI\n", encoding="utf-8")
    chunks = [
        {
            "id": "s1",
            "text": "We evaluate our framework on standard synthetic images in simulation.",
            "meta": {"source_path": str(md_path), "heading_path": "Experiments", "page_start": 3},
        },
        {
            "id": "s2",
            "text": "In our hardware experimental setup, a 1550 nm SWIR laser and an InGaAs photodiode detector are used.",
            "meta": {"source_path": str(md_path), "heading_path": "Experimental setup", "page_start": 4},
        },
    ]
    rows, _, _ = build_project_evidence_matrix(
        [
            {
                "key": "k_swir",
                "title": "SWIR-SPI",
                "sourceName": "SWIR-SPI.pdf",
                "sourcePath": str(md_path),
                "shelfItemKind": "citation",
                "citationRoute": "system_a",
            }
        ],
        objective="Compare systems\n[Dimension Focus | dataset_or_experiment: 1550 nm InGaAs detector]",
        db_dir=tmp_path,
        corpus_chunks=chunks,
    )
    assert "1550 nm" in rows[0]["cells"]["dataset_or_experiment"]["value"]

