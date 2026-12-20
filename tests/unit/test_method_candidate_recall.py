"""Require a local action, not a coincidence across headings, phases or sentences."""
from __future__ import annotations

from copy import deepcopy

import pytest

from kb.chinese_method_evidence import method_targets, prioritize_method_claim
from kb.evidence_questions import _words
from kb.multi_evidence_retrieval import _covered_by_sentence

_TAIL = "实验采用什么批量？Iris 和 Nova 的 PSNR 数值各是多少？"


def test_method_coverage_cannot_be_assembled_from_neighboring_sentences():
    probe = "模型怎样调整稀疏权重 sparse weight"
    for text, expected in [
        ("We adjust the sparse weights in every block.", True),
        ("Our input stream is sparse. We adjust the weights in every block.", False),
        ("The first mask is sparse.\n\nWe vary the weight in the next stage.", False),
    ]:
        assert _covered_by_sentence(probe, [(set(_words(text)), text)]) == expected


@pytest.mark.parametrize(("query", "claim"), [
    ("作者如何用字典对特征进行参数化？", "We parameterize the features using a dictionary of edge filters."),
    ("如何在下采样时消除噪声相关性？", "We adopt a downsampling technique for noise decorrelation."),
    ("如何结合亮度与模糊调整窗口？", "We update the window geometry to adapt to brightness and blur."),
    ("高光谱图像使用什么解码器？", "We construct a decoder for hyperspectral image restoration."),
    ("作者实际生成的图像与输入有什么区别？", "We introduce a new mechanism to generate a clearer image from the input."),
    ("怎样利用高频细节？", "We refine the high-frequency details at every stage."),
])
def test_procedure_terms_are_sentence_local(query, claim):
    targets = method_targets(query + _TAIL)
    assert any(t.score(claim) >= 5 for t in targets)
    for bad in (claim[:-1], "Previous work. " + claim, "Figure 2. " + claim,
                "In future work, " + claim, claim.replace("We ", "We would ")):
        assert not any(t.score(bad) for t in targets)


def test_non_equivalent_processes_do_not_share_votes():
    target, = method_targets("如何用下采样去除噪声相关性？" + _TAIL)
    assert not target.score("We use random sampling to estimate noise correlation.")
    target, = method_targets("怎样利用高频细节？" + _TAIL)
    assert not target.score("We refine the low-frequency details at every stage.")
    target, = method_targets("实际测量时如何生成输入图像？" + _TAIL)
    assert "actual" in target.conditions


def test_named_change_describes_the_requested_subject():
    target, = method_targets("Atlas 的稀疏结构在优化时有什么变化？" + _TAIL)
    assert target.score("The sparse structure of Atlas evolves during optimization.") >= 5
    assert not target.score("Compared with Atlas, the sparse structure of Nova evolves during optimization.")
    assert not target.score("The sparse structure of Atlas never changes during optimization.")
    assert not target.score("The cost of Atlas changes during data processing.")


def test_method_candidate_preserves_a_named_result_with_zero_regional_votes():
    query = "字典中的特征如何参数化？" + _TAIL
    result = "Iris (PSNR = 31.4) was slightly ahead of Nova (PSNR = 30.9) on this task."
    method = "We parameterize the features with a dictionary of local patterns."
    rows = [{"text": text, "score": 0.05, "meta": {
        "page_start": n, "page_end": n, "chunk_id": str(n), "source_path": "sample.md",
    }} for n, text in enumerate(["General overview.", "Setup.", result, "An extra paragraph.", method], 1)]
    before = deepcopy(rows)
    values = [[4, 0, 0], [0, 4, 0], [0, 0, 0], [1, 0, 0], [3, 0, 0]]
    order = prioritize_method_claim(query, rows, list(range(5)), 4, values)
    assert order == [0, 1, 2, 4, 3] and rows == before
    rows[-1]["score"] = 0
    assert prioritize_method_claim(query, rows, list(range(5)), 4, values) == list(range(5))
