"""Only independent experiment questions can share one internal BM25 probe."""

from __future__ import annotations

from itertools import permutations
from types import SimpleNamespace

import pytest

from kb import multi_evidence_retrieval as retrieval
from kb.retriever import BM25Retriever


METHOD = "Luma 注意力模块如何融合上一层的空间特征？"
DATA = "Vega 训练集一共包含多少幅图像？"
RESULT = "相比现有算法，Orion 的图像重建精度提高了多少？"
FEATURE = "卷积网络的空间特征如何融合到位置编码中？"
EFFECT = "集成策略怎样影响 Iris 的质量与精度？"


@pytest.mark.parametrize("questions", [
    (METHOD, DATA, RESULT),
    (FEATURE, DATA, EFFECT),
    (FEATURE, DATA, "计算 Iris 误差时，比较了哪些像素的亮度值？"),
    ("进行图像映射后再反演，Luma 在这两个步骤中如何提取空间特征？",
     "从训练集的图像中采样多少个不同大小的图块？", EFFECT),
])
def test_whole_experiment_questions_keep_local_conditions_and_comparisons(questions):
    probes = {retrieval.independent_lookup("".join(order)) for order in permutations(questions)}
    assert probes == {"".join(questions)}


@pytest.mark.parametrize("prompt", [
    RESULT + DATA + "请按原顺序回答，" + METHOD,
    RESULT + DATA + "依据上一问，" + METHOD,
    RESULT + DATA + "该模块如何融合上一层的空间特征？",
    RESULT + DATA + "Luma 在这两个步骤中如何提取空间特征？",
    RESULT + DATA + "怎样训练和初始化卷积网络？",
    EFFECT + "训练集上的初始学习率和批量大小是多少？" + METHOD,
    "与 Orion 相比，图像重建精度改善多少？" + DATA + METHOD,
    "与 Vega 相比，图像 PSNR 提升多少？" + DATA + METHOD,
    "与前者相比，Iris 的图像重建精度改善多少？" + DATA + METHOD,
    EFFECT + FEATURE + METHOD,
])
def test_no_reordering_with_ambiguous_roles_or_referents(prompt):
    assert retrieval.independent_lookup(prompt) == prompt


def test_experiment_order_only_for_offline_current_paper_bm25(monkeypatch):
    probes = []

    def product(query, *args, **kwargs):
        probes.append(query)
        return [], [], query, False, []

    monkeypatch.setattr(retrieval, "_product_search", product)
    index = BM25Retriever([{"text": "Feature extraction uses an attention module."}])
    prompt = RESULT + DATA + METHOD
    retrieval.search_hits_with_fallback(prompt, index, 4, None, current_paper=True)
    retrieval.search_hits_with_fallback(prompt, index, 4, None, full_library=True)
    retrieval.search_hits_with_fallback(prompt, index, 4, None, current_paper=True, local_terms=["gain"])
    settings = SimpleNamespace(text_api_key="configured")
    retrieval.search_hits_with_fallback(prompt, index, 4, settings, current_paper=True)
    assert probes == [METHOD + DATA + RESULT, prompt, prompt, prompt]
