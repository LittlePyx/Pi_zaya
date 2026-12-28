"""Whole-question semantic cues stay local to offline sentence selection."""
from __future__ import annotations

from itertools import permutations

import pytest

from kb.agent.question_relations import method_relation
from kb.agent.question_sentences import _supports
from kb.evidence_excerpt_cues import excerpt_cues
from kb.evidence_questions import complete_questions, question_parts

_METHOD = "为了在尽可能节省内存的前提下保持原有信息并提升运行效率，作者如何连接编码器与解码器的特征"
_OTHERS = ("训练集有多少张图像", "评价采用什么指标")
_TEXT = "We connect and fuse features between the encoder and decoder using skip connections."


def _part(method):
    return complete_questions("？".join((method, *_OTHERS)) + "？")[0]


def test_complete_question_retains_late_concepts_without_extending_bm25_terms():
    part = _part(_METHOD)
    assert len(part.terms) == 26
    assert "decoder" not in part.terms
    assert {"encoder", "decoder", "feature"} <= part.keywords
    assert _supports(part, _TEXT, excerpt_cues([part], _TEXT)[0]) >= 4
    for order in permutations((_METHOD, *_OTHERS)):
        parts = complete_questions("？".join(order) + "？")
        assert parts[order.index(_METHOD)] == part
    other = "？".join((_METHOD.replace("，", ""), *_OTHERS)) + "？"
    assert question_parts(other)[0].terms == complete_questions(other)[0].terms


def test_hyphenated_model_name_is_not_a_generic_suffix():
    part = _part("Q-Net 如何将编码器和解码器的特征融合")
    assert part.names == ("q-net",)
    for model in ("Net", "Z-Net", "Q-Net-Base"):
        sentence = _TEXT.replace("We connect", f"We use {model} to connect")
        assert not _supports(part, sentence, excerpt_cues([part], sentence)[0])
    sentence = _TEXT.replace("We connect", "We use Q-Net to connect")
    assert _supports(part, sentence, excerpt_cues([part], sentence)[0]) >= 4


@pytest.mark.parametrize("question,answer,wrong", [
    (_METHOD, _TEXT, _TEXT.replace("decoder", "pooling layer")),
    ("查询和键如何聚类", "We cluster the keys and queries using their embeddings.",
     "We cluster keys using their embeddings."),
    ("如何实现逆扩散", "We use a learned model to reverse the diffusion process.",
     "We use a learned model for the forward diffusion process."),
    ("性能排名第二的是哪种方法", "The second-best method achieves a lower score.",
     "Our method ranks first in the second experiment."),
])
def test_relation_needs_specific_direction_and_object(question, answer, wrong):
    assert method_relation(question, answer) > 0
    assert method_relation(question, wrong) < 0
