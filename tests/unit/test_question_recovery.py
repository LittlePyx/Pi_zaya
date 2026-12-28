"""Direct evidence must survive as an entire, addressable sentence."""
from __future__ import annotations

import pytest

from kb.agent.question_display import visible_scores
from kb.agent.question_pool import QuestionPool
from kb.agent.question_sentences import _sentences, rank_sentences
from kb.evidence_questions import complete_questions


def _hit(text, key="a", page=2):
    return {"text": text, "score": 1.0, "meta": {
        "chunk_id": key, "source_path": "paper.md", "page_start": page, "page_end": page,
    }}


def _propose(prompt, text):
    query = "本文方法的输入是什么？作者采用了什么优化器？" + prompt + "？"
    parts = complete_questions(query)
    assert len(parts) == 3
    pool = QuestionPool("paper.md")
    hit = _hit(text)
    pool.add("", [hit])
    proposals = rank_sentences(query, parts, pool)[prompt]
    return [text[p.span.start:p.span.end] for p in proposals]


@pytest.mark.parametrize("heading", ["A. Network Architecture", "3.2 Training Details", "Experimental Setup"])
def test_heading_leaves_original_offsets_and_decimal_intact(heading):
    sentence = "We trained the encoder on 64 images at a learning rate of 0.001."
    text = "Prior work.\n" + heading + "\n" + sentence
    [(quote, span)] = _sentences(text)
    assert text[span.start:span.end] == quote == sentence


def test_do_not_strip_condition_as_heading():
    text = "Without augmentation\nWe trained the encoder on 64 images for 100 epochs."
    assert not list(_sentences(text))


_COST = "使用翻转和转置时，峰值信噪比相对基线提高多少，运行时间有增加吗"
_GAIN = "Our method uses flip and transpose and improves PSNR over the baseline by 0.5 dB"
_EXCEPTION = "本文方法在哪个测试数据集上的表现没有改善"


@pytest.mark.parametrize(("question", "sentence"), [
    (_COST, _GAIN + " without significantly increasing runtime."),
    (_EXCEPTION, "Our model improves performance on all tested datasets except the Coast dataset."),
])
def test_keep_exception_attached_and_refuse_to_credit_truncated_display(question, sentence):
    assert _propose(question, sentence) == [sentence]
    parts = complete_questions("模块怎样融合？训练集有多少图像？" + question + "？")
    assert visible_scores(parts, _hit(sentence), sentence)[2] > 0
    assert not visible_scores(parts, _hit(sentence), sentence.rsplit(" ", 2)[0])[2]


@pytest.mark.parametrize(("question", "sentence"), [
    (_COST, _GAIN + " without increasing memory usage."),
    (_COST, _GAIN.replace("transpose", "noise") + " without increasing runtime."),
    (_COST, _GAIN.replace("improves", "may improve") + " without increasing runtime."),
    (_COST, _GAIN + " without increasing runtime if the device is idle."),
    (_EXCEPTION, "Our model improves performance on all tested datasets except one."),
    (_EXCEPTION, "Our model does not improve performance on all tested datasets except Coast."),
])
def test_do_not_promote_an_unrelated_or_hypothetical_exception(question, sentence):
    assert not _propose(question, sentence)


def test_unjoinable_first_span_does_not_block_a_second_proposal():
    from kb.agent.question_admission import _admissible
    from kb.agent.question_sentences import Answer
    from kb.evidence_page_spans import PageSpan

    first = "We used a small convolutional network for feature extraction."
    second = "We extracted features using a CNN trained on paired frames."
    anchor = "Our validation images were obtained from two hospitals."
    pool = QuestionPool("paper.md")
    source = _hit(anchor + " This entire paragraph must remain visible." * 9 + " " + first)
    pool.add("", [source, _hit(second, "b")])
    a, b = pool.blocks
    end = len(source["text"])
    choices = [Answer(a, PageSpan(end - len(first), end), 10, 1), Answer(b, PageSpan(0, len(second)), 8, 2)]
    assert [x[0].key for x in _admissible(choices, pool, {a: 0}, [source], [anchor])] == [b]
    assert not list(_admissible(choices, pool, {a: 0}, [source], [first]))


@pytest.mark.parametrize("page, copies, expected", [(2, 1, 2), (3, 1, 1), (2, 2, 1)])
def test_restore_exact_tail_only_once_and_on_the_original_page(page, copies, expected):
    from kb.agent.question_display import _restore_whole

    suffix = "increases the accuracy of our detector by 4% without increasing inference time"
    hits = [_hit(suffix)] + [_hit("Our method " + suffix, str(j), page) for j in range(copies)]
    selection = [(1, hits[0])]
    result = _restore_whole(selection, [0], hits, [h["text"] for h in hits], [[0]] + [[5]] * copies)
    assert result[0][0] == expected
    assert selection == [(1, hits[0])]


_ARCH = "Atlas 的高频和低频分支中，编码器和解码器各用几个模块？"
_ANCHOR = "Atlas has an encoder and a decoder with several parallel paths."
_COUNT = "The encoder and decoder of the high-frequency and low-frequency branches each use three modules."


def _extend(first, text, raw, **flags):
    from kb.agent.question_continuations import retain_single_answers

    hit = _hit(text)
    hit["meta"].update(local_evidence_excerpt=raw, **flags)
    peers = [_hit("The test images were chosen by independent readers.", str(i)) for i in range(3)]
    result = retain_single_answers(first + "本文用了哪种优化器？训练集里一共有多少张图像？", [hit, *peers])
    assert hit["meta"]["local_evidence_excerpt"] == raw
    return result[0]["meta"]


@pytest.mark.parametrize("count, keep", [
    (_COUNT, True),
    (_COUNT.replace("each", "together"), False),
    (_COUNT.replace("each", "may each"), False),
    (_COUNT.replace("low-frequency", "other"), False),
    (_COUNT.replace("decoder", "projection head"), False),
    (_COUNT.replace("modules", "epochs"), False),
])
def test_encoder_decoder_count_must_apply_to_both(count, keep):
    from kb.excerpt_boundaries import displayed_excerpt

    text = _ANCHOR + " Intermediate representations are shared. " + count
    meta = _extend(_ARCH, text, _ANCHOR)
    raw = meta["local_evidence_excerpt"]
    visible = displayed_excerpt(raw, meta) or raw
    assert _ANCHOR in visible and (count in visible) == keep


@pytest.mark.parametrize("change", ["Other", "Atlas2", "Prior work on Atlas"])
def test_missing_or_wrong_architecture_is_not_inherited(change):
    anchor = _ANCHOR.replace("Atlas", change)
    assert _extend(_ARCH, anchor + " " + _COUNT, anchor)["local_evidence_excerpt"] == anchor


@pytest.mark.parametrize("count, restored", [("两", True), ("三", False)])
def test_restore_elided_metrics_only_when_count_agrees(count, restored):
    from kb.excerpt_boundaries import displayed_excerpt

    lead = "We test Atlas on the Sea and Coast benchmarks."
    target = "For both datasets, our model achieves the best PSNR and SSIM metrics."
    tail = "We also measure the time needed for inference."
    raw = " ".join((lead, target, tail))
    meta = _extend("Atlas 在 Sea 和 Coast 上的哪" + count + "项评价指标最佳？", raw, raw,
                   local_excerpt_joined=True, local_excerpt_gaps=[[len(lead), raw.index(tail)]])
    visible = displayed_excerpt(raw, meta)
    assert lead in visible and tail in visible and (target in visible) == restored


@pytest.mark.parametrize(("result", "bound"), [
    ("PSNR and SSIM scores to 29.1dB and 0.81", True),
    ("SSIM of 0.81 and PSNR of 29.1 dB", True),
    ("PSNR and SSIM scores to 29.1dB on Set5", False),
    ("PSNR and SSIM scores to 29.1dB in Table 3", False),
    ("PSNR and RMSE scores to 29.1dB and 0.81", False),
])
def test_paired_metrics_need_two_actual_readings(result, bound):
    from kb.agent.question_relations import paired_readout

    assert (paired_readout("模型的 PSNR 和 SSIM 分别达到了多少", "Our model improves " + result + ".") > 0) == bound


@pytest.mark.parametrize("questions", [
    ("为了提高图像重建质量，作者引入了哪种模块？",
     "Nova 用哪个框架实现，使用了什么显卡？", "在 Coast 上 Nova 的 PSNR 提高了多少？"),
    ("Iris 在第二阶段用什么模块融合图像特征？",
     "Iris 的训练集有多少幅图像？", "与现有算法相比，Atlas 在室内图像上的精度提高了多少？"),
    ("为了利用图像先验，作者把图像复原表述为哪两个子问题？",
     "Luna 的步长和最大迭代次数设为多少？", "在 Coast 和 Beach 上，Luna 的哪些指标达到最佳水平？"),
])
def test_settings_can_be_last_without_changing_the_probe(questions):
    from itertools import permutations

    from kb.multi_evidence_retrieval import independent_lookup

    assert {independent_lookup("".join(order)) for order in permutations(questions)} == {"".join(questions)}


@pytest.mark.parametrize("cue", ["依据下一问", "先回答", "根据前两题", "按照题目顺序", "在第二阶段用它"])
def test_do_not_move_ordered_or_dependent_requests(cue):
    from kb.multi_evidence_retrieval import independent_lookup

    prompt = "图像重建精度提升了多少？" + cue + "，Atlas 如何融合特征？Nova 用哪个框架和显卡？"
    assert independent_lookup(prompt) == prompt
