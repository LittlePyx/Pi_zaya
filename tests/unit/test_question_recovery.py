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
