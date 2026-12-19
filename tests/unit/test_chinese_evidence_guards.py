"""Keep subject bindings and metric roles intact when handling Chinese compound questions."""
from __future__ import annotations

from itertools import permutations

import pytest

from kb.agent.companion_passages import companion_passages
from kb.agent.local_passage import bilingual_support
from kb.agent.runner import _assess_retrieval_confidence
from kb.evidence_questions import question_parts
from kb.multi_evidence_retrieval import independent_lookup

_QUERY = "训练批量和学习率是多少？质量评估使用什么指标？相机曝光如何标定？"


@pytest.mark.parametrize("followup", ["学习率呢？", "学习率是多少？", "测试集呢？"])
def test_followup_cannot_migrate_to_another_model(followup):
    query = "Alpha 的批量大小是多少？" + followup + "Zeta 的初始学习率是多少？"
    lookup = independent_lookup(query)
    assert lookup == query
    assert question_parts(lookup)[1].context == ("alpha",)


def test_elliptical_question_is_not_sorted_like_three_independent_subjects():
    prompt = "训练批量和学习率是多少？测试集呢？相机的曝光时间是多少？"
    assert independent_lookup(prompt) == prompt
    clauses = ["Alpha 的学习率是多少？", "Beta 的测试集是什么？", "Zeta 的优化器是什么？"]
    assert {independent_lookup("".join(p)) for p in permutations(clauses)} == {"".join(clauses)}


def _hit(i, text):
    return {"text": text, "id": str(i), "score": 0.02,
            "meta": {"page_start": i, "page_end": i, "source_path": "study.md", "chunk_id": str(i),
                     "local_evidence_excerpt": text}}


@pytest.mark.parametrize("text", [
    "Quality metrics for CPU and GPU are in the appendix.",
    "We evaluate the quality metrics on DIV2K and COCO.",
    "The quality metrics for CNN and RNN are not reported.",
    "The quality metrics are computed using the CPU and GPU.",
    "The quality metrics include PSNR on DIV2K.",
    "The quality metrics are RMSE and RMSE.",
    "The quality metrics are omitted for RGB and IR cameras.",
])
def test_unrelated_acronyms_cannot_admit_a_weak_hit_or_reserve_a_companion(text):
    hit = _hit(1, text)
    assert bilingual_support(_QUERY, hit, check_detail=True) == (2, False)
    assert not _assess_retrieval_confidence(
        _QUERY, [hit], scope_context={"query_scope": "current_paper"}, local_passages=True,
    )["usable_hits"]
    rows = [_hit(1, "We set the training batch size to 16 and the learning rate to 0.025."),
            _hit(2, "We calibrated the camera exposure in daylight."),
            _hit(3, "The camera exposure settings are shown below."), _hit(4, "A detailed overview follows.")]
    rows[0]["text"] += " " + text
    assert companion_passages(_QUERY, rows, current_paper=True) == rows


@pytest.mark.parametrize("text", [
    "The quality metrics are RMSE and MAE.",
    "We report PSNR and SSIM as the two image quality metrics.",
    "PSNR and SSIM are used as quality metrics.",
    "We use quality metrics (PSNR and SSIM) for this comparison.",
    "The quality metrics include PSNR [1] and SSIM [2].",
    "The following image quality metrics were used: PSNR, SSIM, and LPIPS.",
    "Quality metrics such as PSNR and MS-SSIM are reported on DIV2K.",
])
def test_explicit_metric_lists_still_support_local_evidence(text):
    assert bilingual_support(_QUERY, _hit(1, text), check_detail=True) == (2, True)
