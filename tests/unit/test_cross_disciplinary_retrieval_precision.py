from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from kb.dashscope_reranker import maybe_rerank_hits_with_dashscope
from kb.library_dual_anchor import enrich_library_hits_with_complementary_passages
from kb.product_query_policy import deterministic_query_variants, translate_query_for_search
from kb.retrieval_engine import (
    _should_skip_reference_like_snippet,
    _source_prompt_match_score,
)
from kb.retrieval_heuristics import _is_noise_snippet_text, _should_bypass_kb_retrieval


def test_bypass_kb_retrieval_never_drops_activation_or_loss_function_queries() -> None:
    assert _should_bypass_kb_retrieval(
        "把非线性激活函数全部删掉、只用元素级乘法门控和简化通道注意力的图像恢复基线模型叫什么？"
    ) is False
    assert _should_bypass_kb_retrieval("What loss function and random projection matrix are used?") is False
    assert _should_bypass_kb_retrieval("用 Python 写一个生成随机数的示例代码") is True
    assert _should_bypass_kb_retrieval("write a python hello world script") is True


def test_query_translation_avoids_image_figure_and_image_free_reconstruction_traps() -> None:
    s = SimpleNamespace(api_key=None)

    attneave = translate_query_for_search(
        s,
        "人类视觉感知中，图像信息主要集中在轮廓以及拐角处，设计了什么实验验证信息冗余？",
    )
    assert attneave is not None
    assert "visual perception" in attneave
    assert "contours" in attneave
    assert "redundancy" in attneave
    assert "figure" not in attneave.split()

    fmnist = translate_query_for_search(
        s,
        "作为手写数字数据集的直接替代品，28x28 灰度服装商品图像数据集训练集和测试集各有多少？",
    )
    assert fmnist is not None
    assert "28x28" in fmnist
    assert "Fashion-MNIST" in fmnist
    assert "grayscale" in fmnist
    assert "figure" not in fmnist.split()

    img_free = translate_query_for_search(
        s,
        "无需重建图像、直接利用单像素测量信号完成目标分类的思路是什么？",
    )
    assert img_free is not None
    assert "image-free" in img_free
    assert "classification" in img_free
    assert "reconstruction" not in img_free.split()


def test_source_prompt_match_ignores_generic_hyphenated_adjectives_and_resolves_aliases() -> None:
    duarte_oe2020_q = (
        "Duarte 等人在 Single-Pixel Imaging via Compressive Sampling (2008) 中分析了哪四种方案？"
        "以及 Single-pixel imaging 12 years on 如何总结单像素成像的优缺点？"
    )
    assert _source_prompt_match_score(
        duarte_oe2020_q,
        "library/NatPhoton-2019-Principles and prospects for single-pixel imaging.en.md",
    ) == 0.0
    assert _source_prompt_match_score(
        duarte_oe2020_q,
        "library/Single-pixel_imaging_via_compressive_sampling.en.md",
    ) >= 8.0
    assert _source_prompt_match_score(
        duarte_oe2020_q,
        "library/OE-2020-Single-pixel imaging 12 years on a review.en.md",
    ) >= 8.0

    assert _source_prompt_match_score(
        "ECCV 2022 的 NAFNet 为什么去掉非线性激活？",
        "library/ECCV-2022-Simple Baselines for Image Restoration.en.md",
    ) >= 7.5
    assert _source_prompt_match_score(
        "比较 s2ISM、iISM 和 QCLFM 三种显微方法",
        "library/NatPhoton-2025-Structured detection for super-resolution in laser scanning microscopy.en.md",
    ) >= 7.5


def test_frontmatter_byline_and_subpath_references_are_filtered() -> None:
    byline = (
        "# Single-pixel imaging 12 years on: a review\n"
        "**GRAHAM M. GIBSON**,${}[1,2]$ **STEVEN D. JOHNSON**,${}[1,3]$ AND **MILES J. PADGETT**${}[1,4]$\n"
        "https://www.gla.ac.uk/schools/physics/ourresearch/groups/optics/"
    )
    assert _is_noise_snippet_text(byline) is True

    numbered_ref = (
        "1. M. F. Duarte, M. A. Davenport, R. G. Baraniuk, "
        "“Single-pixel imaging via compressive sampling,” IEEE Signal Process. Mag. 25, 83–91 (2008)."
    )
    assert _should_skip_reference_like_snippet(
        numbered_ref,
        heading_path="Adaptive foveated single-pixel imaging / REFERENCES AND NOTES",
        question="自适应中央凹单像素成像系统的帧率是多少？",
    ) is True


def test_dual_anchor_focuses_explicit_papers_and_pairs_pros_with_cons(tmp_path: Path) -> None:
    review_md = tmp_path / "OE-2020-Single-pixel imaging 12 years on a review.en.md"
    review_md.write_text(
        "<!-- kb_page: 16 -->\n"
        "## 9. Conclusions\n\n"
        "We have provided a review of both single-pixel imaging and computational ghost imaging techniques "
        "over the past twelve years and discussed modulation hardware and sampling strategy.\n\n"
        "We have discussed two major advantages of single-pixel imaging which both relate to the choice "
        "of the single-pixel detector type, enabling low-cost short-wave infrared and time-resolved LiDAR.\n\n"
        "From very early on in the development of single-pixel imaging there has been much research into "
        "ways to reduce both the data acquisition time and the image reconstruction time, which remain key limitations.\n",
        encoding="utf-8",
    )
    distractor_md = tmp_path / "Distractor.en.md"
    distractor_md.write_text("<!-- kb_page: 2 -->\n## Results\nUnrelated 28 m away result.\n", encoding="utf-8")

    hits = [
        {
            "id": "doc:oe2020",
            "score": 58.0,
            "text": (
                "We have provided a review of both single-pixel imaging and computational ghost imaging techniques "
                "over the past twelve years and discussed modulation hardware and sampling strategy."
            ),
            "meta": {
                "source_path": str(review_md),
                "explicit_doc_match_score": 12.0,
            },
        },
        {
            "id": "doc:distractor",
            "score": 42.0,
            "text": "Unrelated 28 m away result.",
            "meta": {
                "source_path": str(distractor_md),
                "explicit_doc_match_score": 0.0,
            },
        },
    ]

    enriched = enrich_library_hits_with_complementary_passages(
        hits,
        prompt="Single-pixel imaging 12 years on 如何总结单像素成像的优缺点？",
    )
    assert len(enriched) == 1
    assert "two major advantages" in enriched[0]["text"]
    assert "data acquisition time" in enriched[0]["text"]


def test_dashscope_reranker_default_zero_prefix_can_promote_top1() -> None:
    s = SimpleNamespace(
        text_api_key="sk-test",
        text_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        vision_api_key="",
        vision_base_url="",
    )
    hits = [
        {"id": "lexical_distractor", "score": 22.0, "text": "generic microscopy paper", "meta": {"heading_path": "Intro"}},
        {"id": "true_semantic_top1", "score": 19.0, "text": "Fashion-MNIST 28x28 70,000 grayscale", "meta": {"heading_path": "Abstract"}},
        {"id": "tail", "score": 12.0, "text": "other passage", "meta": {"heading_path": "Method"}},
    ]
    out, trace = maybe_rerank_hits_with_dashscope(
        "服装商品手写数字替代数据集",
        hits,
        settings_obj=s,
        explicit_enabled=True,
        scorer_override=lambda _pairs: [0.12, 0.96, 0.05],
    )
    assert trace["applied"] is True
    assert trace["protected_prefix"] == 0
    assert out[0]["id"] == "true_semantic_top1"
    assert len(deterministic_query_variants("Hadamard 与 Fourier 单像素成像对比")) >= 1
