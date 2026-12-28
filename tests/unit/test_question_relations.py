from __future__ import annotations

import pytest

from kb.agent.question_pool import QuestionPool
from kb.agent.question_relations import result_matches
from kb.agent.question_sentences import rank_sentences
from kb.evidence_questions import complete_questions


def _answer(prompt, text):
    query = prompt + "？训练批量是多少？测试集中有多少幅图像？"
    pool = QuestionPool("example.md")
    pool.add("", [{"text": text, "score": 1, "meta": {
        "chunk_id": "p1", "page_start": 5, "page_end": 5, "source_path": "example.md",
    }}])
    return bool(rank_sentences(query, complete_questions(query), pool)[prompt])


@pytest.mark.parametrize(("prompt", "text"), [
    ("为求解 Nimbus 模型，作者设计了什么优化算法",
     "We designed a proximal optimization algorithm to solve the proposed Nimbus model."),
    ("判别器分数与阈值满足什么关系时才更新权重",
     "When the discriminator score is below the threshold, we update the weights."),
    ("为了降低扩散模型的计算开销，ALPHA 用什么输入替代随机噪声",
     "ALPHA accepts a coarse image instead of random noise as the diffusion input."),
])
def test_explicit_operation_must_be_in_the_same_sentence(prompt, text):
    assert _answer(prompt, text)
    assert not _answer(prompt, text.replace("designed", "did not design").replace(
        "we update", "we may update").replace("accepts", "might accept"))


def test_single_name_or_threshold_alone_is_not_an_answer():
    q = "为求解 Nimbus 模型，作者设计了什么优化算法"
    assert not _answer(q, "We designed an efficient solver for a different model. Nimbus was also evaluated.")
    assert not _answer(q, "We used the Nimbus model for all the experiments.")
    q = "判别器分数与阈值满足什么关系时才更新权重"
    assert not _answer(q, "We update the weights when the error is below a threshold.")
    assert not _answer(q, "We update the threshold for the discriminator after each iteration.")


def test_reverse_substitution_cannot_replace_the_method():
    q = "为了降低计算开销，ALPHA 用什么输入替代随机噪声"
    assert not _answer(q, "ALPHA accepts random noise instead of a coarse input image.")
    assert not _answer(q, "ALPHA replaces the input image with random noise.")


def test_conditions_metrics_and_ordered_settings_must_agree():
    q = "卷积核从 9 改到 11，峰值信噪比和结构相似度提高了多少"
    assert result_matches(q, "Changing from 9 to 11 improves PSNR and SSIM.")
    for case in ("5 to 9", "11 to 9", "19 to 11", "9 to 11.5"):
        assert not result_matches(q, f"Changing from {case} improves PSNR and SSIM.")
    assert not result_matches(q, "Changing from 9 to 11 improves PSNR.")
    assert not result_matches(q, "References [9] and [11] improve PSNR and SSIM.")
    assert not result_matches("线性策略下 LPIPS 从第几步变差", "With a linear schedule LPIPS improves after 8 steps.")
    assert not result_matches("线性策略下 LPIPS 从第几步变差", "LPIPS degrades after 8 steps.")
    assert result_matches("线性策略下 LPIPS 从第几步变差", "With a linear schedule LPIPS worsens after 8 steps.")
