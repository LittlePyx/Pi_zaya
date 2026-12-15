"""Data-free controls for the unseen passage and physical-page evaluations."""
from __future__ import annotations

from copy import deepcopy

import pytest

from tools.research_qa import audit_unseen_questions as audit
from tools.research_qa.unseen_page_anchors import page_anchors, page_scores
from tools.research_qa.unseen_question_sources import Paper, Question, peer_papers
from tools.research_qa.visible_evidence_control import LocalTurn


def _tables():
    ids = [f"collection/conf/record_{i}" for i in (10, 1, 24)]
    return {
        "corpus": [{"id": uid, "text": f"Paragraph number {i}."} for i, uid in enumerate(ids)],
        "queries": [{"id": uid, "text": f"Where is method {uid}?"} for uid in ("b", "a", "c")],
        "qrels": [{"query-id": q, "corpus-id": ids[i], "score": "1"}
                  for q, i in [("b", 0), ("a", 1), ("a", 0), ("c", 2)]],
        "top_ranked": [{"query-id": uid, "corpus-ids": ids.copy()} for uid in ("b", "a", "c")],
    }


def test_full_source_sorted_by_numeric_paragraph_identifier_and_rank_independent(tmp_path):
    source = _tables()
    other = deepcopy(source)
    for r in other["top_ranked"]:
        r["corpus-ids"].reverse()
    paper, = peer_papers(source)
    assert list(peer_papers(other)) == [paper]
    assert [r["meta"]["chunk_id"].split("_")[-1] for r in paper.rows] == ["1", "10", "24"]
    assert [q.uid for q in audit.first_pair(paper.questions)] == ["a", "c"]
    assert "/" not in paper.name
    result = audit.evaluate([paper], tmp_path, register_only=True)
    assert result["pair_ids"] == {paper.name: ["a", "c"]}
    assert not list(tmp_path.iterdir())
    assert not result["details"] and not result["results"]
    assert "Paragraph number" not in str(result) and "Where is method" not in str(result)


def test_refuse_incomplete_scopes_repeated_ids_or_cross_paper_qrels():
    for field, extra in [
        ("qrels", {"query-id": "a", "corpus-id": "elsewhere_9", "score": 1}),
        ("top_ranked", {"query-id": "a", "corpus-ids": ["collection/conf/record_10"]}),
        ("corpus", {"id": "collection/conf/record_1", "text": "Duplicate."}),
    ]:
        data = _tables()
        data[field].append(extra)
        with pytest.raises(ValueError):
            list(peer_papers(data))
    data = _tables()
    data["top_ranked"][1]["corpus-ids"].pop()
    with pytest.raises(ValueError, match="Scope"):
        list(peer_papers(data))


def test_qasa_exact_length_nfkc_casefold_and_unique_physical_page():
    a, b, c = "Ａ" * 64, "b" * 64, "c" * 63
    pages = [".".join("a" * 64) + " " + a + " " + b, b + c]
    result = page_anchors(pages, {1: [a], 2: [b], 3: [c], 4: ["a" * 32, "a" * 32], 5: [a, b]})
    assert result == {1: {1: {"a" * 64}}, 2: {}, 3: {}, 4: {}, 5: {1: {"a" * 64}}}
    assert not page_anchors(["a" * 35, "a" * 36], {0: [a]})[0]
    assert not page_anchors([a], {0: ["a" * 34 + " […] " + "a" * 35]})[0]


def test_never_borrow_an_anchor_from_another_slot_page_or_source():
    a, b = "a" * 64, "b" * 64
    goal = {1: {a, b}}
    meta = {"source_path": "p.md", "page_start": 1, "page_end": 1}
    hit = {"text": " ".join(a), "meta": meta}
    hidden = LocalTurn([hit], {})
    assert page_scores(hidden, "p.md", goal) == dict(found=1, shown=0, visible=0)
    for text in (b, a[:40], a[:32] + " […] " + a[32:], a[:32] + "…" + a[32:]):
        assert page_scores(LocalTurn([hit], {0: text}), "p.md", goal) == dict(found=1, shown=1, visible=0)
    for bad in ({"page_start": 2, "page_end": 2}, {"page_end": 2}, {"source_path": "q.md"}):
        turn = LocalTurn([dict(hit, meta={**meta, **bad})], {0: a})
        assert not any(page_scores(turn, "p.md", goal).values())
    assert page_scores(LocalTurn([hit], {0: a.upper()}), "p.md", goal) == dict(found=1, shown=1, visible=1)


def test_pair_uses_numeric_order_and_the_whole_set_of_eligible_pages():
    questions = [Question(i, prompt, anchors={p: {"x" * 64} for p in pages}) for i, prompt, pages in [
        (10, "last", [4]), (3, "repeat", [2, 3]), (1, "repeat", [1]), (2, "also shares", [1, 2]), (9, "ok", [3]),
    ]]
    assert [q.uid for q in audit.first_pair(questions)] == [1, 9]


def test_product_receives_only_unlabelled_input_and_separate_questions_are_reused(monkeypatch, tmp_path):
    paper, = peer_papers(_tables())
    asked = []

    def ask(db, source, prompt):
        assert db == tmp_path / paper.name and source == paper.name
        asked.append(prompt)
        return LocalTurn(paper.rows[:2], {0: "First."})

    monkeypatch.setattr(audit, "ask", ask)
    result = audit.evaluate([paper], tmp_path, register_only=False)
    assert asked == [
        "Where is method a?", "Where is method b?", "Where is method c?", "Where is method a? Where is method c?",
    ]
    assert result["results"]["paired"] == result["results"]["single"]
    assert result["results"]["all"] == {"found": {"groups": 2}, "shown": {"groups": 1}}
    assert result["results"]["paired"]["found"] == {"groups": 1, "both": 0}
    with pytest.raises(ValueError):
        audit.evaluate([Paper("../elsewhere", paper.rows, paper.questions)], tmp_path, register_only=True)


def test_second_pair_excludes_even_duplicate_text_of_a_previous_question(tmp_path):
    paper, = peer_papers(_tables())
    ids = [r["meta"]["chunk_id"] for r in paper.rows]
    extended = Paper(paper.name, paper.rows, paper.questions + [
        Question("d", "Where is method a?", paragraphs={ids[2]}),
        Question("e", "Which samples?", paragraphs={ids[0]}),
    ])
    first = audit.evaluate([extended], tmp_path, register_only=True)
    second = audit.evaluate([extended], tmp_path, register_only=True, second_pair=True)
    assert first["pair_ids"][paper.name] == ["a", "c"]
    assert second["pair_ids"][paper.name] == ["b", "e"]
    assert first["corpus_sha256"] == second["corpus_sha256"]
    assert first["selection_sha256"] != second["selection_sha256"]
    assert first["questions"] == 5 and second["questions"] == 2
