from __future__ import annotations

from pathlib import Path

from kb.rag import build_messages
from kb.table_math_grounding import (
    build_deterministic_table_stats_block,
    build_equation_symbol_legend_block,
)


def test_deterministic_table_stats_from_structured_metric_and_markdown_table() -> None:
    hits = [
        {
            "text": (
                "Table 1. Motion deblurring benchmark. GoPro PSNR (higher is better): "
                "DeblurGAN-v2 = 29.55; MPRNet = 32.66; Restormer = 32.92; NAFNet = 33.69"
            ),
            "meta": {
                "source_path": "lib/deblur.md",
                "structured_kind": "table_metric",
                "table_number": 1,
                "table_metric_label": "GoPro PSNR",
                "table_metric_direction": "↑",
            },
        },
        {
            "text": "\n".join(
                [
                    "| Method | LPIPS ↓ | Latency (ms) |",
                    "| --- | --- | --- |",
                    "| Baseline | 0.184 | 48.0 |",
                    "| FastSPI | 0.122 | 12.0 |",
                    "|MidSPI | 0.140 | 20.0 |",
                ]
            ),
            "meta": {
                "source_path": "lib/spi.md",
                "table_number": 2,
            },
        },
    ]

    block = build_deterministic_table_stats_block(hits)
    assert "DETERMINISTIC TABLE ARITHMETIC SUMMARY" in block
    assert "[1] Table 1 · GoPro PSNR (↑ higher is better, n=4): 1st = NAFNet (33.69), 2nd = Restormer (32.92, Δ = +0.77" in block
    assert "lowest = DeblurGAN-v2 (29.55, total span = +4.14)" in block
    assert "[2] Table 2 · LPIPS ↓ (↓ lower is better, n=3): 1st (lowest) = FastSPI (0.122), 2nd = MidSPI (0.140, Δ = -0.018" in block
    assert "[2] Table 2 · Latency (ms) (↓ lower is better, n=3): 1st (lowest) = FastSPI (12.0), 2nd = MidSPI (20.0, Δ = -8 / -40.00%)" in block


def test_equation_symbol_legend_extracts_from_snippets_and_adjacent_markdown(tmp_path: Path) -> None:
    md_file = tmp_path / "NeRF-SCI.en.md"
    md_file.write_text(
        "\n".join(
            [
                "# NeRF-SCI",
                "",
                "## 2. Method",
                "",
                "Given the scene volume, we render camera measurements along each ray:",
                "",
                "$$",
                "C(r) = \\int_{t_n}^{t_f} T(t)\\sigma(r(t)) c(r(t), d) dt \\tag{1}",
                "$$",
                "",
                "where $T(t)$ denotes the accumulated transmittance along the ray, "
                "$\\sigma(r(t))$ represents the volume density at 3D point $r(t)$, "
                "and $c(r(t), d)$ is the view-dependent emitted radiance.",
            ]
        ),
        encoding="utf-8",
    )

    hits = [
        {
            "text": "$$\nC(r) = \\int_{t_n}^{t_f} T(t)\\sigma(r(t)) c(r(t), d) dt \\tag{1}\n$$",
            "meta": {
                "source_path": str(md_file),
                "structured_kind": "equation",
                "line_start": 7,
                "line_end": 9,
                "page_start": 3,
            },
        }
    ]

    prompt = "请解释公式 (1) 中各个变量符号的物理意义"
    legend = build_equation_symbol_legend_block(prompt, hits)
    assert "SOURCE-BACKED EQUATION SYMBOL LEGEND:" in legend
    assert "`$T(t)$`: the accumulated transmittance along the ray [1, p.3]" in legend
    assert "`$\\sigma(r(t))$`: the volume density at 3D point" in legend
    assert "`$c(r(t), d)$`: view-dependent emitted radiance [1, p.3]" in legend

    msgs = build_messages(prompt, [], hits)
    assert "SOURCE-BACKED EQUATION SYMBOL LEGEND:" in msgs[-1]["content"]


def test_deterministic_table_stats_groups_tied_winners_and_reports_distinct_runner_up() -> None:
    hits = [
        {
            "text": (
                "Table 6. Image Denoising Results on SIDD. SIDD PSNR (higher is better): "
                "MPRNet [37] = 39.71; Uformer [36] = 39.77; Restormer [41] = 40.02; "
                "MAXIM [32] = 39.96; Baseline (ours) = 40.30; NAFNet (ours) = 40.30"
            ),
            "meta": {
                "source_path": "lib/nafnet.md",
                "structured_kind": "table_metric",
                "table_number": 6,
                "table_metric_label": "SIDD PSNR",
                "table_metric_direction": "↑",
            },
        },
        {
            "text": "\n".join(
                [
                    "| Method | RMSE ↓ |",
                    "| --- | --- |",
                    "| ModelA | 0.120 |",
                    "| ModelB | 0.120 |",
                    "| ModelC | 0.150 |",
                ]
            ),
            "meta": {"source_path": "lib/err.md", "table_number": 3},
        },
    ]

    block = build_deterministic_table_stats_block(hits)
    assert "Tied 1st = Baseline (ours) & NAFNet (ours) (40.30)" in block
    assert "next-highest (runner-up) = Restormer [41] (40.02, Δ = +0.28 / +0.70%)" in block
    assert "lowest = MPRNet [37] (39.71, total span = +0.59)" in block
    assert "Tied 1st (lowest) = ModelA & ModelB (0.120), next-lowest (runner-up) = ModelC (0.150, Δ = -0.03 / -20.00%)" in block


def test_equation_symbol_legend_isolates_named_target_paper_and_keeps_inline_math() -> None:
    hits = [
        {
            "score": 57.0,
            "text": (
                "$$\n\\mathbf{Y} = \\sum_{i=1}^{N} \\mathbf{X}_i \\odot \\mathbf{M}_i + \\mathbf{Z}\n$$\n"
                "where $Y, X_i \\in \\mathbb{R}^{H \\times W}$ are the captured compressed image and the $i^{th}$ virtual image "
                "within exposure time, respectively; $N$ is the temporal CR, and $Z \\in \\mathbb{R}^{H \\times W}$ is the measurement noise."
            ),
            "meta": {
                "source_path": "lib/CVPR-2024-SCINeRF.en.md",
                "page_start": 4,
            },
        },
        {
            "score": 1.8,
            "text": "where $Y^p$ denotes the uncoded panchromatic measurement and $\\Phi^p$ is the grayscale forward operator.",
            "meta": {
                "source_path": "lib/ICCV-2019-Computational-Hyperspectral-Imaging.en.md",
                "page_start": 4,
            },
        },
    ]

    legend = build_equation_symbol_legend_block("SCINeRF 的 SCI 前向成像公式与变量物理含义是什么？", hits)
    assert "`$Y, X_i \\in \\mathbb{R}^{H \\times W}$`: captured compressed image and the $i^{th}$ virtual image within exposure time [1, p.4]" in legend
    assert "`$N$`: temporal CR [1, p.4]" in legend
    assert "`$Z \\in \\mathbb{R}^{H \\times W}$`: measurement noise [1, p.4]" in legend
    assert "Y^p" not in legend
    assert "Phi^p" not in legend
