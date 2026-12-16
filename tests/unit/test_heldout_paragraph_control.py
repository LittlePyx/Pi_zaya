from __future__ import annotations

import json

import pytest

from tools.research_qa.audit_default_local_turns import _fixture
from tools.research_qa.audit_qasper_holdout import disjoint_pair, evaluate, load_records, paragraphs, training_partition


def _records():
    a = "Granite crystals were recorded in the polar granite inventory using a crystal counter."
    b = "The amber sensor acquired 300 readings for the thermal calibration experiment."
    c = "A repeated paragraph is deliberately excluded as an ambiguous annotation."

    def question(uid, prompt, *texts, missing=False):
        answer = {"unanswerable": missing, "evidence": list(texts)}
        return {"question_id": uid, "question": prompt, "answers": [{"answer": answer}]}

    return {"2401.12345": {
        "full_text": [{"paragraphs": [a, b, c, c]}],
        "qas": [question("0", "How was the inventory taken?", c),
                question("1", "Which readings?", b, missing=True),
                question("2", "What recorded the granite crystals?", a),
                question("3", "What was the granite inventory?", a, b),
                question("4", "How many readings did the amber sensor acquire?", b)],
    }}


def test_heldout_is_separate_from_existing_mixed_inputs():
    new, _ = _fixture("heldout")
    mixed, _ = _fixture("mixed")
    assert len(mixed["sources"]) == 25 and len(mixed["cases"]) == 43
    assert not set(mixed["sources"]) & set(new["sources"])
    assert len(new["sources"]) == 8 and len(new["cases"]) == 20
    assert sum(len(c["groups"]) for c in new["cases"]) == 48
    assert all(c["split"] == "validation" for c in new["cases"])


def test_control_excludes_ambiguous_missing_and_overlapping_labels(tmp_path):
    records = _records()
    paper, record = next(iter(records.items()))
    rows = paragraphs(paper, record)
    assert all("page_start" not in r["meta"] for r in rows)
    assert [q[0] for q in disjoint_pair(rows, record["qas"])] == ["2", "4"]
    bad = tmp_path / "substitute.json"
    bad.write_text(json.dumps(records), encoding="utf8")
    for split in ("dev", "train", "test"):
        with pytest.raises(ValueError, match=f"unmodified QASPER {split}"):
            load_records(bad, split)


def test_training_controls_are_disjoint_complete_and_order_independent():
    docs = {f"2401.{n:05}": {"qas": []} for n in range(30)}
    study = training_partition(docs, check=False)
    check = training_partition(docs, check=True)
    assert study and check and not study.keys() & check.keys()
    assert study | check == docs
    assert check.keys() == training_partition(dict(reversed(list(docs.items()))), check=True).keys()


def test_control_uses_source_paragraph_ids_after_storage(tmp_path):
    setup = evaluate(_records(), tmp_path, register_only=True)
    assert not setup["results"] and not list(tmp_path.iterdir())
    report = evaluate(_records(), tmp_path, register_only=False)
    assert setup["selection_sha256"] == report["selection_sha256"]
    for mode in ("single", "paired"):
        for key in ("found", "shown"):
            assert report["results"][mode][key] == {"groups": 2, "both": 1}


def test_follow_up_pairs_repeat_neither_prompts_nor_question_ids(tmp_path):
    from tools.research_qa.audit_qasper_holdout import _pair_at

    records = _records()
    paper, record = next(iter(records.items()))
    rows = paragraphs(paper, record)
    questions = record["qas"]
    assert _pair_at(rows, questions, 2) == _pair_at(rows, questions, 3) == []
    for uid, index, prompt in [
        ("5", 2, questions[2]["question"]), ("6", 2, "How many crystals?"), ("7", 4, "What material?"),
        ("8", 2, "How many crystals? "), ("9", 2, "Where was the inventory taken?"), ("a", 4, "Which sensor?"),
    ]:
        questions.append(dict(questions[index], question=prompt, question_id=uid))
    for n, expected in enumerate((["2", "4"], ["6", "7"], ["9", "a"]), 1):
        assert [item[0] for item in _pair_at(rows, questions[::-1], n)] == expected
    three = evaluate(records, tmp_path, register_only=True, third_pair=True, sentences=True)
    assert three["third_pair"] and "second_pair" not in three and three["papers"] == 1
    assert three["selection_sha256"] != evaluate(records, tmp_path, register_only=True, second_pair=True)["selection_sha256"]
    assert not three["results"] and not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="one pair"):
        evaluate(records, tmp_path, register_only=True, second_pair=True, third_pair=True)
