"""Local study questions should expose the literal method, with its qualifications."""
from __future__ import annotations

from copy import deepcopy

import pytest

from kb.agent.local_passage import prepare_local_passages
from kb.evidence_methods import method_answers, method_requests
from kb.evidence_questions import question_parts


def _scores(query: str, sentence: str) -> list[float]:
    return method_answers(question_parts(query), method_requests(query), sentence)


_DATA = "What is the size of the dataset? What metrics did they use?"
_SUBJECT = "What evaluation metrics did Aster use on the test set? What corpus was used?"


@pytest.mark.parametrize(("query", "background", "answer"), [
    (_DATA, "Dataset size is discussed again in the section on dataset sizes.",
     "We collected 2 million webpages for our corpus from public archives."),
    ("What evaluation metrics were used? What dataset did they use?",
     "Our evaluation metrics were chosen after a review of the evaluation challenge.",
     "We assess our runs by precision and recall at 10."),
    ("What dataset did they use? Which metrics were used?",
     "The dataset and overall statistics are reported in the appendix.",
     "Our corpus is drawn from the Greenstone archival project."),
    ("What baselines did they use? Which languages were studied?",
     "Baselines are discussed in our baselines section.",
     "We compare against a nearest neighbor baseline across all trials."),
    ("What was the improvement? What corpus was used?",
     "The model shows an improvement in all settings.",
     "Our method improved performance by 6.3 percentage points."),
    ("使用哪些评估指标？数据集来自哪里？", "评估指标与有关模型一同在下文中详细描述。",
     "本研究采用准确率和召回率来评估分类结果。"),
])
def test_show_the_complete_statement_within_the_same_hit(query, background, answer):
    row = {"text": background + " " + answer, "score": 0.1, "meta": {"chunk_id": "1", "source_path": "P.md"}}
    original = deepcopy(row)
    assert _scores(query, answer)[0] > _scores(query, background)[0]
    prepared = prepare_local_passages([row], query, [query], [])
    assert prepared[0]["meta"]["local_evidence_excerpt"] == answer
    assert row == original


@pytest.mark.parametrize("sentence", [
    "We report F1 on the test set.",
    "Asteria reports F1 on the test set.",
    "Aster reports F1 on the validation set.",
    "Aster reports […] accuracy on the test set.",
    "Should Aster report the test accuracy?",
    "In future work we will measure the test accuracy for Aster.",
    "If we used Aster, our test recall could be higher.",
])
def test_do_not_reward_another_subject_or_a_hypothetical_result(sentence):
    assert not _scores(_SUBJECT, sentence)[0]
    assert _scores(_SUBJECT, "Aster reports F1 on the test set.")[0]


def test_requested_metric_cannot_be_supplied_by_a_different_metric():
    q = "What test metrics including precision and recall are reported? Which corpus was used?"
    assert not _scores(q, "We report test precision and F1.")[0]
    assert _scores(q, "We report test precision, recall and F1.")[0]
    assert not any(_scores("What is the training batch size? What metrics were used?", "We report F1."))


@pytest.mark.parametrize("text", [
    "Each batch contains 120 samples.",
    "We read 40 webpages per batch from the corpus.",
    "Each batch from this dataset has 2 million words.",
    "The appendix is 42 pages long.",
    "We hope to gather 20,000 samples in the future.",
    "Every batch includes 5 million queries from this dataset.",
])
def test_batch_or_future_quantity_is_not_the_size_of_the_study(text):
    assert not _scores(_DATA, text)[0]


@pytest.mark.parametrize(("question", "sentence"), [
    ("How does the method compare with other models?", "The model improved accuracy by 14%."),
    ("What factors affect performance?", "Our validation split contains 5% of all observations."),
    ("What was the improvement?", "Performance improved when we used 100% of the training set."),
    ("What was the improvement?", "Our score increased to 99% relative to the last run."),
    ("What was the improvement?", "We saw an improvement in 20% of the trials."),
    ("What was the improvement?", "We plan to increase performance by 18%."),
    ("What was the improvement?", "The model could improve performance by 8%."),
    ("How much did test accuracy improve?", "Test accuracy did not change; validation accuracy rose by 3%."),
    ("How much did test accuracy improve?", "Test accuracy was stable but validation accuracy improved by 3%."),
    ("How much did overhead decrease?", "We achieved a 7% increase in throughput."),
    ("How much did overhead decrease?", "We reduced costs by 10%, while overhead remained constant."),
    ("How much did accuracy improve?", "We reduced costs by 10%; accuracy remained constant."),
    ("性能提高了多少？", "本研究采用数据的50%进行训练，性能也有所提高。"),
])
def test_percentage_requires_a_requested_change_in_the_subject(question, sentence):
    assert not _scores(question + " What corpus was used?", sentence)[0]


@pytest.mark.parametrize(("question", "sentence"), [
    ("What was the improvement?", "We observed an increase of 3.5 percentage points."),
    ("What was the improvement?", "The model achieved a 6% relative improvement."),
    ("How much did overhead decrease?", "We reduced the median overhead by about 17%."),
    ("How much did overhead decrease?", "Overhead actually increased by 10%."),
    ("性能提高了多少？", "模型性能提高了2.5个百分点。"),
])
def test_a_measured_change_can_also_contradict_the_question(question, sentence):
    assert _scores(question + " What corpus was used?", sentence)[0] > 0

def test_existing_dimension_policy_has_precedence_over_the_generic_percentage_bonus():
    q = "How much did latency decrease? What corpus was used?"
    assert not method_requests(q)
    assert not any(_scores(q, "Latency decreased by 18%."))


_CROWD = "Where do their samples come from? Was crowdsourcing used to label the messages?"
_ACTION = "Crowd-sourced workers rated the accuracy of all captions."
_ADVICE = "Crowdsourcing platforms should consider disagreement among annotators."


def test_crowd_work_can_earn_a_slot_but_never_authorize_a_hit_or_name_a_platform():
    from kb.agent.local_passage import local_method_statement
    from kb.evidence_method_balance import balance_methods

    rows = [{"id": str(i), "text": text, "score": 0.1, "meta": {
        "source_path": "harbor.md", "chunk_id": str(i), "page_start": i, "page_end": i,
    }} for i, text in enumerate([
        "Annotators compared captions for each scene.",
        "Archives may be used to construct a dataset.",
        _ADVICE,
        "We obtained the samples from the Riverfield dataset.",
        "A study of training costs begins here.", _ACTION,
        "Crowdsourcing platforms can select annotators in many ways.",
    ], 1)]
    original = deepcopy(rows)
    order = balance_methods(question_parts(_CROWD), method_requests(_CROWD), rows, list(range(len(rows))), 6)
    assert order[0] == 0 and {3, 5} <= set(order[:4])
    assert rows == original and sorted(order) == list(range(len(rows)))
    query = "Where do their samples come from? Did they use a crowdsourcing platform for annotation?"
    hit = {**rows[2], "text": _ADVICE + " " + _ACTION}
    chosen = prepare_local_passages([hit], query, [query], [])[0]
    assert chosen["meta"]["local_evidence_excerpt"] == _ACTION
    assert not local_method_statement(query, chosen)


@pytest.mark.parametrize("sentence", [
    _ACTION, "We recruited 12 crowdsourced annotators.", "We used a crowd-sourcing platform.",
    "We did not use crowdsourcing for this task.", "本研究采用了众包标注。", "我们没有使用众包标注。",
])
def test_only_a_report_of_use_or_nonuse_earns_the_method_bonus(sentence):
    assert _scores(_CROWD, sentence)[1]
    assert _scores("样本来自哪里？是否采用众包标注？", sentence)[1]


@pytest.mark.parametrize("sentence", [
    _ADVICE, "We plan to use crowdsourcing.", "We used crowdsourcing in an earlier study.",
    "Did the authors use crowdsourcing?", "Crowdsourced workers should be trained.",
    "We used crowdsourced data from earlier work.", "我们的目标是招募众包标注者。",
])
def test_recommendations_and_prior_studies_do_not_report_this_annotation_task(sentence):
    assert not _scores(_CROWD, sentence)[1]


@pytest.mark.parametrize("question", [
    "Which crowdsourcing platform was used?", "How many crowd-sourced annotators participated?",
    "Did they use a model to verify the crowdsourced labels?", "Did Gale use crowdsourcing?",
    "Did they use 300 crowdsourced workers?", "Was the crowdsourced data used for training?",
    "使用了哪个众包平台？", "是否采用众包数据训练模型？",
])
def test_crowd_work_does_not_identify_a_service_quantity_subject_or_training_source(question):
    assert not _scores("Where did the samples come from? " + question, _ACTION)[1]


@pytest.mark.parametrize(("lead", "question", "sentence"), [
    ("Which waves did they transfer?", "Did transferring the values harm precision?",
     "The transfer affected channel noise but did not harm precision."),
    ("How did they remove samples?", "How does removing the echo affect delay?",
     "We remove the weak echo before fitting the curve."),
    ("Which layers are convolutional?", "How is the convolution applied to images?",
     "We used a convolutional encoder for the latest set of images."),
])
def test_one_question_cannot_consume_another_questions_morphological_match(lead, question, sentence):
    from kb.agent.excerpt_windows import ExcerptFocus

    def scores(parts):
        focus = ExcerptFocus(" ".join(parts))
        row = focus._sentence(sentence, 0, len(sentence), set(), (False, False))
        assert row
        return row.scores

    other = "How long was the walk?"
    expected = scores([other, question])[1]
    assert expected > 0
    assert scores([lead, question])[1] == expected
    assert scores([question, lead])[0] == expected


@pytest.mark.parametrize("first", [True, False])
def test_a_transfer_result_keeps_its_negation_and_reports_the_direction_verbatim(first):
    q = "Which waves did they transfer? Did transferring the values harm precision?"
    result = "The transfer affected channel noise but did not harm precision."
    background = "The channel had low precision, and we excluded the older values."
    text = " ".join((result, background) if first else (background, result))
    row = {"text": text, "meta": {"source_path": "station.md", "chunk_id": "2"}}
    original = deepcopy(row)
    quoted = prepare_local_passages([row], q, [q], [])[0]
    assert row == original and quoted["meta"]["local_evidence_excerpt"] == result


_STRUCTURE = "What is the architecture of the dual residual network?"
_PARTS = "The dual residual network has two parallel convolutional modules feeding one decoder."


@pytest.mark.parametrize(("request_text", "statement"), [
    (_STRUCTURE, _PARTS),
    ("What is the structure of the Ridge encoder?", "Our Ridge encoder consists of 12 self-attention layers."),
    ("双通道网络的结构是什么？", "双通道网络由两条并联分支组成，每条分支含一个独立编码器。"),
])
def test_explicit_parts_answer_a_structure_question_before_a_repeated_architecture_name(request_text, statement):
    from kb.agent.excerpt_context import describes_structure

    query = request_text + " Which languages were evaluated?"
    assert describes_structure(question_parts(query)[0], statement)
    lead = "We ran the dual residual network architecture on the languages that were evaluated."
    hit = {"text": lead + " " + statement, "meta": {"source_path": "device.md", "chunk_id": "item"}}
    before = deepcopy(hit)
    assert prepare_local_passages([hit], query, [], [])[0]["meta"]["local_evidence_excerpt"] == statement
    assert hit == before


@pytest.mark.parametrize(("question", "statement"), [
    ("Which languages were evaluated?", _PARTS),
    (_STRUCTURE, "The other dual residual network has two parallel branches."),
    (_STRUCTURE, "The dual residual network has two errors in the upper layers."),
    (_STRUCTURE, "The dual residual network has two outputs per encoder."),
    (_STRUCTURE, "If the dual residual network has two branches, then training might be unstable."),
    (_STRUCTURE, "The dual residual network has two decoders?"),
    (_STRUCTURE, "The dual residual network is compared with a system which has two encoders."),
    ("双通道网络的结构是什么？", "超双通道网络由两个编码器构成。"),
])
def test_another_object_or_an_incidental_count_cannot_supply_the_requested_structure(question, statement):
    from kb.agent.excerpt_context import describes_structure

    assert not describes_structure(question_parts(question + " How many epochs were used?")[0], statement)
