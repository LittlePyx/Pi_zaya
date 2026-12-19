"""A count and a list are different evidence for compound reading questions."""
from __future__ import annotations

from copy import deepcopy

from kb.agent import tools
from kb.evidence_excerpt_cues import excerpt_cues
from kb.evidence_fields import _dataset_detail
from kb.evidence_questions import question_parts
from kb.multi_evidence_retrieval import search_hits_with_fallback


def test_bilingual_probes_preserve_the_subject_of_each_question():
    queries = []

    class EmptyIndex:
        def search(self, query, top_k):
            queries.append(query)
            return []

    prompt = "去噪实验用了哪些数据集？怎样衡量感知质量和保真度？"
    search_hits_with_fallback(prompt, EmptyIndex(), 6, None, allow_translate=False)
    assert prompt in queries
    assert any("denoising" in q and "dataset" in q and "quality" not in q for q in queries)
    assert any("quality" in q and "perceptual" in q and "fidelity" in q and "denoising" not in q for q in queries)
    a, b, c = question_parts("参考图块是如何匹配的？频域假设是什么？采样频率是多少？")
    assert {"reference", "patch"} <= a.keywords and "image" not in a.keywords
    assert not b.asks_for_value and c.asks_for_value


def test_dataset_and_split_evidence_cannot_borrow_details_across_sentences():
    parts = question_parts("Which public datasets were used? How was the training data split?")
    inventory = "We used two public datasets for this study: Harbor and Meadow."
    count = "We used two public datasets for this study."
    sizes = "We split the training data into 80% for fitting and 20% for calibration."
    distractor = "We split the training data. The gain was 12% and the error was 3%."

    def score(text, i):
        return excerpt_cues(parts, text)[i].score

    assert score(inventory, 0) > score(count, 0)
    assert score(count, 0) == score(count + " The methods include Harbor and Meadow.", 0)
    assert score(sizes, 1) > score(distractor, 1)
    assert not _dataset_detail(parts[0], {"dataset"}, "The datasets include Meadow and Meadow.")
    assert not _dataset_detail(parts[0], {"dataset"}, "The datasets contain 500 and 600 images.")


def test_visible_answer_keeps_the_list_as_well_as_other_answers():
    prompt = "Which public datasets were included? How long did training take? What was the validation accuracy?"
    sentences = [
        "Our training took 12 hours on a single GPU.",
        "The validation accuracy was 82% without augmentation.",
        "Our experiments included two public datasets.",
        "We evaluated the method using public datasets.",
        "We used two public datasets: Harbor and Meadow.",
    ]
    hits = [
        {"text": s + " Additional details are reported in the appendix.", "id": str(i),
         "meta": {"source_path": "study.md", "page_start": i, "page_end": i, "local_evidence_excerpt": s}}
        for i, s in enumerate(sentences, 1)
    ]
    original = deepcopy(hits)
    answer = tools._fallback_grounded_answer(prompt, hits)
    assert all(s.rstrip(".") in answer for s in (sentences[0], sentences[1], sentences[4]))
    assert "Meadow [5]" in answer and answer.count("\n- ") == 4
    assert hits == original
    hits[4]["meta"]["evidence_ready"] = False
    assert "Meadow" not in tools._fallback_grounded_answer(prompt, hits)
