from __future__ import annotations

from kb.answer_constraint_guard import (
    build_prompt_constraint_guard_block,
    enforce_user_answer_constraints,
    parse_user_answer_constraints,
)
from kb.rag import build_messages
from kb.retriever import BM25Retriever


def test_parse_user_answer_constraints_extracts_brevity_and_negative_topics() -> None:
    zh_prompt = "请压缩成两句：只说 SCINeRF 和 SCIGS 各自的场景表示，不展开位姿优化、首创性或性能，100字以内。"
    c_zh = parse_user_answer_constraints(zh_prompt)
    assert c_zh.max_sentences == 2
    assert c_zh.max_chars == 100
    assert c_zh.strict_brevity is True
    assert set(c_zh.excluded_topics) == {"metrics", "pose", "novelty"}

    en_prompt = "In two sentences under 40 words, state the scene representations without discussing benchmark metrics or camera poses."
    c_en = parse_user_answer_constraints(en_prompt)
    assert c_en.max_sentences == 2
    assert c_en.max_words == 40
    assert set(c_en.excluded_topics) == {"metrics", "pose"}


def test_enforce_user_answer_constraints_strips_prepended_shells_and_metric_tails() -> None:
    prompt = "请压缩成两句：只说 SCINeRF 和 SCIGS 各自的场景表示，不展开位姿优化、首创性或性能，100字以内。"
    polluted = (
        "该方法将 SCI 的物理成像过程作为 NeRF 训练的一部分 [2]。\n\n"
        "论文摘要的核心主张是：SCIGS 是面向 SCI 的 3DGS 变体，可从单张压缩图像重建动态 3D 场景。\n\n"
        "SCINeRF 采用隐式神经辐射场（NeRF）表示连续三维场景 [2]。"
        "SCIGS 采用显式三维高斯泼溅（3DGS）表示动态三维场景 [1]。"
        "此外它在多个合成数据集上超越了基线方法。\n\n"
        "已核对的原文要点：Table 2 Bear SSIM ↑: SCINeRF = .7974; SCIGS = .9137 [1]."
    )

    cleaned = enforce_user_answer_constraints(polluted, prompt=prompt)
    assert "该方法将" not in cleaned
    assert "论文摘要的核心主张" not in cleaned
    assert "已核对的原文要点" not in cleaned
    assert "SSIM" not in cleaned
    assert "数据集上超越" not in cleaned
    assert "SCINeRF 采用隐式神经辐射场（NeRF）表示连续三维场景 [2]。" in cleaned
    assert "SCIGS 采用显式三维高斯泼溅（3DGS）表示动态三维场景 [1]。" in cleaned


def test_dangling_pronoun_disambiguated_even_without_brevity_constraint() -> None:
    raw = (
        "该方法将 SCI 的物理成像过程作为 NeRF 训练的一部分。\n\n"
        "SCINeRF 基于隐式 NeRF [1]，而 SCIGS 基于显式 3DGS [2]。"
    )
    cleaned = enforce_user_answer_constraints(raw, prompt="对比 SCINeRF 和 SCIGS 的路线差异")
    assert cleaned.startswith("SCINeRF 将 SCI 的物理成像过程作为 NeRF 训练的一部分。")


def test_rag_build_messages_suppresses_table_stats_when_metrics_excluded() -> None:
    hits = [
        {
            "text": "Table 2. Benchmark. Bear SSIM (higher is better): SCINeRF = 0.7974; SCIGS = 0.9137",
            "meta": {
                "source_path": "lib/SCIGS.en.md",
                "structured_kind": "table_metric",
                "table_number": 2,
                "table_metric_label": "Bear SSIM",
                "table_metric_direction": "↑",
            },
        },
        {
            "text": "SCIGS adapts 3D Gaussian Splatting (3DGS) as an explicit 3D scene representation for SCI.",
            "meta": {"source_path": "lib/SCIGS.en.md", "heading_path": "Abstract"},
        },
    ]
    prompt = "请用两句话说明 SCIGS 的场景表示，不展开性能或实验指标，80字以内。"
    msgs = build_messages(prompt, [], hits)
    user_payload = msgs[-1]["content"]
    assert "DETERMINISTIC TABLE ARITHMETIC SUMMARY" not in user_payload
    assert "STRICT USER OUTPUT CONSTRAINTS (MANDATORY):" in user_payload
    assert "AT MOST 2 sentence(s)" in user_payload

    ret = BM25Retriever(hits)
    ranked = ret.search(prompt, top_k=2)
    assert ranked[0]["meta"].get("structured_kind") != "table_metric"
