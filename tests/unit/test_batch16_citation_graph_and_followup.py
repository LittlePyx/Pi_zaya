from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
import api.routers.library_metadata as library_metadata_router
from kb.config import Settings
from kb.followup_and_unit_policy import (
    expand_math_and_unit_equivalents,
    needs_conversational_followup_resolution,
    resolve_conversational_followup_hint,
)
from kb.in_library_citation_graph import clear_citation_graph_cache
from kb.library_paths import LibraryPaths
from kb.library_store import LibraryStore
from kb.product_query_policy import deterministic_query_variants
from kb.reference_index import INDEX_FILE_NAME


def test_in_library_citation_graph_extracts_citing_passage_and_enforces_chronology(
    tmp_path: Path,
    monkeypatch,
) -> None:
    clear_citation_graph_cache()
    pdf_dir = tmp_path / "pdfs"
    md_dir = tmp_path / "mds"
    db_dir = tmp_path / "db"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    md_dir.mkdir(parents=True, exist_ok=True)
    db_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings(
        text_api_key=None,
        text_base_url="https://api.example.com/v1",
        text_model="deepseek-chat",
        vision_api_key=None,
        vision_base_url="https://api.example.com/v1",
        vision_model="qwen-vl",
        db_dir=db_dir,
        chat_db_path=tmp_path / "chat.sqlite3",
        library_db_path=tmp_path / "library.sqlite3",
        timeout_s=5.0,
        max_retries=0,
    )
    dirs = LibraryPaths(pdf_dir=pdf_dir, md_dir=md_dir, pdf_source="test", md_source="test")
    monkeypatch.setattr(library_metadata_router, "get_settings", lambda: settings)
    monkeypatch.setattr(library_metadata_router, "_resolved_dirs", lambda: dirs)

    pdf_scinerf = pdf_dir / "CVPR-2024-SCINeRF.pdf"
    pdf_scigs = pdf_dir / "ICIP-2025-SCIGS.pdf"
    pdf_old = pdf_dir / "JOpt-2016-EarlyVideo.pdf"
    for p in (pdf_scinerf, pdf_scigs, pdf_old):
        p.write_bytes(b"%PDF-1.4\n%%EOF\n")

    scigs_md_dir = md_dir / pdf_scigs.stem
    scigs_md_dir.mkdir(parents=True, exist_ok=True)
    scigs_md = scigs_md_dir / f"{pdf_scigs.stem}.en.md"
    scigs_md.write_text(
        "\n".join(
            [
                "<!-- kb_page: 1 -->",
                "# SCIGS: 3D Gaussian Splatting from a Snapshot Compressive Image",
                "<!-- kb_page: 2 -->",
                "## 1. Introduction",
                "Recent implicit neural methods [2-4] jointly optimize radiance fields and camera poses from a single compressed measurement.",
                "## References",
                "[3] SCINeRF: Neural Radiance Fields from a Snapshot Compressive Image.",
            ]
        ),
        encoding="utf-8",
    )

    lib_store = LibraryStore(settings.library_db_path)
    lib_store.upsert(
        "sha-scinerf",
        pdf_scinerf,
        citation_meta={
            "title": "SCINeRF: Neural Radiance Fields from a Snapshot Compressive Image",
            "year": "2024",
            "venue": "CVPR",
            "doi": "10.1109/CVPR52733.2024.01234",
        },
    )
    lib_store.upsert(
        "sha-scigs",
        pdf_scigs,
        citation_meta={
            "title": "SCIGS: 3D Gaussian Splatting from a Snapshot Compressive Image",
            "year": "2025",
            "venue": "ICIP",
        },
    )
    lib_store.upsert(
        "sha-old",
        pdf_old,
        citation_meta={
            "title": "Early Single-Pixel Video",
            "year": "2016",
            "venue": "Journal of Optics",
        },
    )

    ref_index = {
        "version": 1,
        "docs": {
            str(scigs_md): {
                "path": str(scigs_md),
                "name": scigs_md.name,
                "refs": {
                    "3": {
                        "num": 3,
                        "title": "SCINeRF: Neural Radiance Fields from a Snapshot Compressive Image",
                        "year": "2024",
                        "doi": "10.1109/CVPR52733.2024.01234",
                    }
                },
            },
            "old-2016": {
                "path": str(md_dir / pdf_old.stem / f"{pdf_old.stem}.en.md"),
                "name": f"{pdf_old.stem}.en.md",
                "refs": {
                    "11": {
                        "num": 11,
                        # Chronologically impossible: 2016 paper cannot cite 2024 SCINeRF
                        "title": "SCINeRF: Neural Radiance Fields from a Snapshot Compressive Image",
                        "year": "2024",
                        "doi": "10.1109/CVPR52733.2024.01234",
                    }
                },
            },
        },
    }
    (db_dir / INDEX_FILE_NAME).write_text(json.dumps(ref_index), encoding="utf-8")

    with TestClient(app) as client:
        res = client.get("/api/library/metadata/citation-graph")
        assert res.status_code == 200
        payload = res.json()
        assert payload["summary"]["total_papers"] == 3
        assert payload["summary"]["edge_count"] == 1
        assert payload["summary"]["connected_papers"] == 2

        edge = payload["edges"][0]
        assert edge["citing_pdf"] == "ICIP-2025-SCIGS.pdf"
        assert edge["cited_pdf"] == "CVPR-2024-SCINeRF.pdf"
        assert edge["ref_num"] == 3
        assert edge["citing_page"] == 2
        assert edge["citing_heading"] == "1. Introduction"
        assert "jointly optimize radiance fields" in edge["citing_snippet"]


def test_multiturn_followup_coreference_and_math_unit_query_expansion() -> None:
    prior_turn_refs = [
        {
            "hits": [
                {
                    "text": "Overview of single-pixel camera architectures.",
                    "meta": {
                        "source_path": "mds/NatPhoton-2019-Principles and prospects for single-pixel imaging.en.md",
                        "title": "Principles and prospects for single-pixel imaging",
                    },
                },
                {
                    "text": "Hadamard binary patterns vs Fourier grayscale fringe patterns.",
                    "meta": {
                        "source_path": "mds/OE-2017-Hadamard single-pixel imaging versus Fourier single-pixel imaging.en.md",
                        "title": "Hadamard single-pixel imaging versus Fourier single-pixel imaging",
                    },
                },
                {
                    "text": "Data-driven, model-driven, and hybrid-driven deep learning strategies.",
                    "meta": {
                        "source_path": "mds/LPR-2025-Advances and Challenges of Single-Pixel Imaging Based on Deep Learning.en.md",
                        "title": "Advances and Challenges of Single-Pixel Imaging Based on Deep Learning",
                    },
                },
            ]
        }
    ]

    q_year_genre = "刚才那篇 2025 综述里的第三个混合驱动策略具体怎么工作？"
    assert needs_conversational_followup_resolution(q_year_genre) is True
    assert "LPR-2025" in resolve_conversational_followup_hint(q_year_genre, prior_turn_refs)

    q_ordinal = "第二篇文献里的图 1 采样图案是怎么生成的？"
    assert needs_conversational_followup_resolution(q_ordinal) is True
    assert "OE-2017" in resolve_conversational_followup_hint(q_ordinal, prior_turn_refs)

    q_cite_num = "上一轮提到的 [3] 有哪些训练数据局限？"
    assert needs_conversational_followup_resolution(q_cite_num) is True
    assert "LPR-2025" in resolve_conversational_followup_hint(q_cite_num, prior_turn_refs)

    q_en_latter = "What sampling advantage does the second paper report?"
    assert needs_conversational_followup_resolution(q_en_latter) is True
    assert "OE-2017" in resolve_conversational_followup_hint(q_en_latter, prior_turn_refs)

    q_explicit = "CVPR-2024-SCINeRF.pdf 的前向成像公式是什么？"
    assert needs_conversational_followup_resolution(q_explicit) is False

    variants_l1 = deterministic_query_variants("压缩感知里为什么用 $l_1$ 范数做稀疏约束？")
    assert any("l1 norm" in v.lower() for v in variants_l1)

    unit_variants = expand_math_and_unit_equivalents("横向分辨率达到 120 nm、轴向景深 5 μm 且波长 $\\lambda$ 可调")
    joined_units = " ".join(unit_variants).lower()
    assert "micrometer" in joined_units
    assert "nanometer" in joined_units
