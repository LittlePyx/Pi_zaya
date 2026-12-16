"""Check the optimized text operations against their literal multilingual contracts."""
from __future__ import annotations

import re

from kb.evidence_precision import claim_granularity
from kb.evidence_priorities import _has_action
from kb.evidence_questions import _words


def test_tokens_keep_digits_special_plurals_and_chinese_stop_boundaries():
    assert _words("a A 1 X₅ 9 Acquisitions, matrices, minibatches and approaches") == [
        "1", "x5", "9", "acquisition", "matrices", "minibatches", "approaches",
    ]
    assert _words("X pre train 3 PRE-training warm-up fine-tune fine tuning") == [
        "pretrain", "3", "pretraining", "warmup", "finetune", "finetuning",
    ]
    assert _words("训练的标签和模型 X₅ 热处理 温度 5 m") == ["训练", "标签", "模型", "x5", "热处", "处理", "温度", "5"]
    assert _words("公式 正文 引用 图像质量 35") == ["公式", "正文", "引用", "图像", "像质", "质量", "35"]
    assert _words("0.01 cycles & σ 1 ± 2 ms") == ["0", "01", "cycle", "1", "2", "ms"]


def test_author_actions_use_original_word_boundaries_in_both_alphabets():
    for text in ("WE USE", "Our Model", "We uſe", "MEASURED", "our approach!", "实验中采用", "ß, obtained"):
        assert _has_action(text)
    for text in ("our models", "xwe use", "reused", "学者used", "measured_1", "unmeasured", ""):
        assert not _has_action(text)


def test_direct_quotes_still_require_full_tokens_and_may_recur_after_a_partial_match():
    for claim in ("aperture 3", "0.5 ± 0.2", "Δt (ms) +", "a.*[b]? test", "光强测试结果为5"):
        boundary = re.compile(r"(?<![A-Za-z0-9_.-])" + re.escape(claim) + r"(?![A-Za-z0-9_-]|\.\d)")
        for left in ("", "some ", "3.", "X", "测", "-", "_", "20"):
            for right in ("", "_total", "-fold", "s", ".", ".2", ".２", "0", "秒", " " + claim):
                text = left + claim + right
                result = claim_granularity(claim + " [1]", [{"text": text}], [{"citation_index": 1}])
                assert result == ("verbatim" if boundary.search(text) else "paraphrase"), text


def test_direct_quotes_do_not_cross_paragraphs_or_override_the_active_excerpt():
    claim = "We measured 42 cycles"
    matches = [{"citation_index": 1}]
    for text in ("We measured\n\n42 cycles", "We measured 42 cycles-long probes"):
        hit = {"text": claim, "meta": {"local_evidence_excerpt": text}}
        assert claim_granularity(claim, [hit], matches) == "paraphrase"
    assert claim_granularity(claim, [{"text": "We measured\n42 cycles"}], matches) == "verbatim"
