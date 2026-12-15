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
