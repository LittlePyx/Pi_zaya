from __future__ import annotations

from copy import deepcopy

from kb.agent import question_candidates as qc
from kb.agent.question_pool import MAX_DEPTH, QuestionPool


def _row(n, source="paper.md"):
    return {"id": str(n), "text": f"The paper presents a new measurement for the case {n}.",
            "meta": {"source_path": source, "page_start": 2, "page_end": 2, "chunk_id": str(n)}, "score": 1.0}


def test_independent_depth_never_changes_bm25_or_public_preview(monkeypatch, tmp_path):
    rows = [_row(i) for i in range(1, 37)]
    before = deepcopy(rows)
    pool = QuestionPool("paper.md")
    calls = []

    def search(q, retriever, limit, *args, **kwargs):
        calls.append((q, limit))
        return rows, [1] * len(rows), q, False, []

    part = qc.complete_questions("激光如何调制？投影距离是多少？误差怎样评估？")[0]
    monkeypatch.setattr(qc, "search_hits_with_fallback", search)
    shown = qc._passages(part, None, tmp_path, 6, set(), pool)
    assert calls == [(part.text + "？", 6)]
    assert len(shown) == 6
    assert pool.blocks[qc.candidate_identity(rows[11])].ranks == {part.text: 12}
    assert len(pool.blocks) == MAX_DEPTH
    assert rows == before


def test_block_preserves_separate_ranks_and_rejects_invalid_rows():
    pool = QuestionPool("paper.md")
    first = _row(1)
    fixed = _row(2)
    fixed["meta"]["local_table_row"] = True
    pool.add("", [fixed, _row(1, "wrong.md"), first, first])
    pool.add("one", [first])
    pool.add("two", [dict(first, score=0), dict(first, text="unrelated"), first])
    assert len(pool.blocks) == 1
    assert pool.blocks[qc.candidate_identity(first)].ranks == {"": 3, "one": 1, "two": 3}
