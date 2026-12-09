from __future__ import annotations

import json
from pathlib import Path

import pytest

from kb.evidence_funnel import diagnose_evidence_funnel
from kb.store import compute_doc_id, save_docs_index, write_doc_chunks
from tools.research_qa.diagnose_evidence_funnel import main as funnel_cli_main
from tools.run_tiered_gates import get_tier_steps, normalize_tier, run_tier


def _seed_mini_kb(
    db_dir: Path,
    *,
    paper_a_ready: bool = True,
    chunk_evidence_ready: bool = True,
    include_paper_b: bool = True,
) -> tuple[str, str]:
    paper_a_path = "library/PaperAlpha.en.md"
    paper_b_path = "library/PaperBeta.en.md"
    doc_a = compute_doc_id(Path(paper_a_path))
    doc_b = compute_doc_id(Path(paper_b_path))

    write_doc_chunks(
        db_dir,
        doc_a,
        [
            {
                "text": (
                    "Compressed sensing transformer reconstruction achieves 34.80 dB PSNR "
                    "on Set11 at 25 percent sampling ratio."
                ),
                "meta": {
                    "source_path": paper_a_path,
                    "source_name": "PaperAlpha",
                    "heading_path": "Experiments / Quantitative Results",
                    "block_id": "blk_alpha_psnr",
                    "evidence_ready": chunk_evidence_ready,
                },
            }
        ],
    )

    docs_payload: dict[str, dict] = {
        doc_a: {
            "path": paper_a_path,
            "num_chunks": 1,
            "index_status": "ready" if paper_a_ready else "failed",
        }
    }

    if include_paper_b:
        write_doc_chunks(
            db_dir,
            doc_b,
            [
                {
                    "text": (
                        "Diffusion prior phase retrieval improves robustness under Poisson "
                        "measurement noise on optical bench targets."
                    ),
                    "meta": {
                        "source_path": paper_b_path,
                        "source_name": "PaperBeta",
                        "heading_path": "Method / Noise Robustness",
                        "block_id": "blk_beta_noise",
                        "evidence_ready": True,
                    },
                }
            ],
        )
        docs_payload[doc_b] = {
            "path": paper_b_path,
            "num_chunks": 1,
            "index_status": "ready",
        }

    save_docs_index(db_dir, docs_payload)
    return paper_a_path, paper_b_path


def test_funnel_attributes_corpus_missing_and_quality_excluded(tmp_path: Path) -> None:
    db_missing = tmp_path / "db_missing"
    _seed_mini_kb(db_missing)
    missing_report = diagnose_evidence_funnel(
        "quantum annealing latency",
        db_dir=db_missing,
        expected_source="NonExistentPaper",
    )
    assert missing_report["first_drop_stage"] == "corpus_missing"
    assert missing_report["ok"] is False

    db_doc_unready = tmp_path / "db_doc_unready"
    _seed_mini_kb(db_doc_unready, paper_a_ready=False)
    unready_report = diagnose_evidence_funnel(
        "transformer reconstruction 34.80 dB PSNR Set11",
        db_dir=db_doc_unready,
        expected_source="PaperAlpha",
    )
    assert unready_report["first_drop_stage"] == "quality_excluded"
    assert any(
        reason.startswith("doc_index_not_ready")
        for reason in unready_report["stages"][0]["exclusion_reasons"]
    )

    db_chunk_unready = tmp_path / "db_chunk_unready"
    _seed_mini_kb(db_chunk_unready, paper_a_ready=True, chunk_evidence_ready=False)
    chunk_report = diagnose_evidence_funnel(
        "transformer reconstruction 34.80 dB PSNR Set11",
        db_dir=db_chunk_unready,
        expected_source="PaperAlpha",
    )
    assert chunk_report["first_drop_stage"] == "quality_excluded"
    assert "chunk_evidence_ready_false" in chunk_report["stages"][0]["exclusion_reasons"]


def test_funnel_attributes_scope_filtered_and_topk_miss(tmp_path: Path) -> None:
    db_dir = tmp_path / "db_scope"
    _paper_a_path, paper_b_path = _seed_mini_kb(db_dir)

    scope_report = diagnose_evidence_funnel(
        "transformer reconstruction 34.80 dB PSNR Set11",
        db_dir=db_dir,
        expected_source="PaperAlpha",
        query_scope="current_paper",
        current_source_path=paper_b_path,
        current_source_name="PaperBeta",
    )
    assert scope_report["first_drop_stage"] == "scope_filtered"
    assert scope_report["stages"][1]["best_unscoped_bm25_rank"] == 1

    topk_miss_report = diagnose_evidence_funnel(
        "optical bench Poisson measurement noise diffusion prior",
        db_dir=db_dir,
        expected_source="PaperAlpha",
        top_k=1,
    )
    assert topk_miss_report["first_drop_stage"] == "retrieval_topk_miss"


def test_funnel_attributes_low_confidence_uncited_verification_and_full_pass(tmp_path: Path) -> None:
    db_dir = tmp_path / "db_end_to_end"
    paper_a_path, _paper_b_path = _seed_mini_kb(db_dir, include_paper_b=False)

    # Stopword-only query ("what method does this paper show") retrieves via BM25 on "paper"/"method",
    # but _confidence_terms strips those stopwords and score < 8.0 -> low_confidence_filtered:
    low_conf_db = tmp_path / "db_low_conf"
    doc_id = compute_doc_id(Path(paper_a_path))
    spans = [
        f"Padding background paragraph {idx} discussing unrelated botanical taxonomy specimens."
        for idx in range(6)
    ]
    write_doc_chunks(
        low_conf_db,
        doc_id,
        [
            {
                "text": " ".join(spans) + " This paper shows a method for calibration.",
                "meta": {
                    "source_path": paper_a_path,
                    "source_name": "PaperAlpha",
                    "heading_path": "Appendix",
                    "evidence_ready": True,
                },
            }
        ],
    )
    save_docs_index(
        low_conf_db,
        {doc_id: {"path": paper_a_path, "num_chunks": 1, "index_status": "ready"}},
    )
    low_conf_report = diagnose_evidence_funnel(
        "what method does this paper show",
        db_dir=low_conf_db,
        expected_source="PaperAlpha",
        query_scope="library",
    )
    assert low_conf_report["first_drop_stage"] == "low_confidence_filtered"

    # Uncited in answer
    uncited_report = diagnose_evidence_funnel(
        "transformer reconstruction PSNR Set11",
        db_dir=db_dir,
        expected_source="PaperAlpha",
        answer="PaperAlpha achieves 34.80 dB PSNR on Set11 without any bracket marker.",
    )
    assert uncited_report["first_drop_stage"] == "uncited_in_answer"

    # Cited in answer, but claim terms have zero lexical overlap with retrieved snippet -> verification_rejected
    rejected_report = diagnose_evidence_funnel(
        "transformer reconstruction PSNR Set11",
        db_dir=db_dir,
        expected_source="PaperAlpha",
        answer="Superconducting qubits maintain millisecond coherence at millikelvin temperatures [1].",
    )
    assert rejected_report["first_drop_stage"] == "verification_rejected"
    assert "citation_evidence_mismatch" in rejected_report["stages"][4]["unsupported_reasons"]

    # Full pass through all 5 stages + CLI exit code check
    out_json = tmp_path / "funnel_pass.json"
    exit_code = funnel_cli_main(
        [
            "--query",
            "transformer reconstruction PSNR Set11",
            "--db-dir",
            str(db_dir),
            "--expected-source",
            "PaperAlpha",
            "--expected-block-id",
            "blk_alpha_psnr",
            "--answer",
            "Compressed sensing transformer reconstruction achieves 34.80 dB PSNR on Set11 [1].",
            "--out",
            str(out_json),
            "--fail-on-drop",
        ]
    )
    assert exit_code == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["first_drop_stage"] == "none"
    assert saved["ok"] is True


def test_tiered_gates_definitions_and_dry_run() -> None:
    assert normalize_tier("pr-fast") == "tier1"
    assert normalize_tier("rc-full") == "tier2"
    with pytest.raises(ValueError):
        normalize_tier("unknown-tier")

    tier1_steps = get_tier_steps("tier1", python_executable="python", npm_executable="npm")
    tier2_steps = get_tier_steps("tier2", python_executable="python", npm_executable="npm")

    assert [s.name for s in tier1_steps] == [
        "architecture_budgets",
        "ruff_lint",
        "research_agent_golden",
        "core_backend_contracts",
    ]
    assert "playwright_smoke" not in {s.name for s in tier1_steps}
    assert {
        "backend_unit_and_sanity",
        "frontend_lint",
        "frontend_build",
        "playwright_smoke",
        "playwright_core",
        "playwright_public_surface",
    }.issubset({s.name for s in tier2_steps})

    dry_summary = run_tier("pr-fast", dry_run=True, python_executable="python", npm_executable="npm")
    assert dry_summary["ok"] is True
    assert dry_summary["dry_run"] is True
    assert dry_summary["step_count"] == 4
    assert all(step["status"] == "dry_run" for step in dry_summary["steps"])
