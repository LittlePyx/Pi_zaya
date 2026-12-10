from __future__ import annotations

from kb.agent.verifier import verify_answer_citations
from kb.numeric_condition_guard import (
    build_cross_paper_evidence_asymmetry_block,
    check_claim_numeric_and_condition_support,
)
from kb.rag import build_messages


def test_verifier_rejects_fabricated_numeric_measurement_despite_high_lexical_overlap() -> None:
    hits = [
        {
            "text": "Restormer achieves 30.12 dB PSNR and 0.901 SSIM on the GoPro motion deblurring benchmark.",
            "meta": {"source_name": "Restormer-2022"},
        }
    ]
    res = verify_answer_citations(
        "Restormer achieves 32.88 dB PSNR on the GoPro motion deblurring benchmark [1].",
        hits,
    )

    assert res.total_claims == 1
    assert res.supported_claims == 0
    assert res.claims[0]["supported"] is False
    assert res.claims[0]["citation_binding"] == "mismatch"
    assert res.claims[0]["unsupported_reason"] == "numeric_value_mismatch"


def test_verifier_accepts_unit_conversion_and_pairwise_delta_summaries() -> None:
    hits = [
        {
            "text": (
                "The focal spot attains a lateral resolution of 120 nm with a reconstruction time of 0.039 s, "
                "improving PSNR from 30.14 dB (baseline) to 31.64 dB (ours) at a sampling rate of 0.25."
            ),
            "meta": {"source_name": "Optics-2024"},
        }
    ]
    answer = (
        "In Fig. 2, the system achieves 0.12 μm lateral resolution and 39 ms reconstruction time at 25% sampling rate [1]. "
        "It improves PSNR by 1.50 dB over the baseline [1]."
    )
    res = verify_answer_citations(answer, hits)

    assert res.total_claims == 2
    assert res.supported_claims == 2
    assert res.evidence_status == "grounded"


def test_verifier_catches_cross_dataset_and_cross_ratio_numeric_splicing() -> None:
    prose_hits = [
        {
            "text": (
                "On the GoPro dataset, Restormer achieves 32.92 dB PSNR, "
                "whereas on the HIDE dataset it achieves 31.22 dB PSNR."
            ),
            "meta": {"source_name": "Restormer-2022"},
        }
    ]
    spliced = verify_answer_citations(
        "On the HIDE dataset, Restormer achieves 32.92 dB PSNR [1].",
        prose_hits,
    )
    assert spliced.supported_claims == 0
    assert spliced.claims[0]["unsupported_reason"] == "numeric_condition_mismatch"

    faithful = verify_answer_citations(
        "On the HIDE dataset, Restormer achieves 31.22 dB PSNR [1].",
        prose_hits,
    )
    assert faithful.supported_claims == 1

    ok_ratio, reason_ratio = check_claim_numeric_and_condition_support(
        "在采样率 10% 条件下，该方法重建图像的 PSNR 达到 34.10 dB [1]。",
        ["实验结果表明：采样率 25% 时 PSNR 达到 34.10 dB；而在采样率 10% 时 PSNR 为 29.45 dB。"],
    )
    assert ok_ratio is False
    assert reason_ratio == "numeric_condition_mismatch"


def test_cross_paper_evidence_asymmetry_block_and_boundary_classification() -> None:
    hits = [
        {
            "text": "SciAdv-2017 achieves a real-time frame rate of 120 fps and 31.5 dB PSNR using adaptive foveated sensing.",
            "meta": {"source_path": "lib/SciAdv-2017.md", "source_name": "SciAdv-2017.md"},
        },
        {
            "text": "Duarte-2008 demonstrates single-pixel compressive imaging with 28.4 dB PSNR on a 256 x 256 DMD.",
            "meta": {"source_path": "lib/Duarte-2008.md", "source_name": "Duarte-2008.md"},
        },
    ]
    prompt = "对比 SciAdv-2017 与 Duarte-2008 的帧率 (FPS) 和 PSNR 指标"
    block = build_cross_paper_evidence_asymmetry_block(prompt, hits)

    assert "CROSS-PAPER EVIDENCE ASYMMETRY GUARD:" in block
    assert "Frame rate / FPS" in block
    assert "found in [SciAdv-2017]" in block
    assert "NOT reported in current retrieved excerpts for [Duarte-2008]" in block
    assert "PSNR / 峰值信噪比" not in block

    msgs = build_messages(prompt, [], hits)
    assert "CROSS-PAPER EVIDENCE ASYMMETRY GUARD:" in msgs[-1]["content"]

    answer = (
        "SciAdv-2017 实现了 120 fps 的帧率与 31.5 dB 的 PSNR [1]，而 Duarte-2008 报告了 28.4 dB 的 PSNR [2]。\n\n"
        "当前检索片段未报告 Duarte-2008 的具体帧率 (FPS) 数据。"
    )
    ver = verify_answer_citations(answer, hits)
    assert ver.total_claims == 1
    assert ver.supported_claims == 1
    assert ver.source_notice_count == 1
    assert ver.evidence_status == "grounded"
