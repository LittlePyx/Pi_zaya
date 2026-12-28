"""A joint question and independent lookups can share raw rankings within one turn."""
from __future__ import annotations

from copy import deepcopy

from kb.retriever import BM25Retriever, TurnBM25Retriever


def _corpus():
    return [{"id": str(i), "text": "Optical imaging uses multiple lenses." if i < 5 else "A separate method.",
             "meta": {"source_path": "paper.md", "page_start": i + 1, "nested": {"keys": [str(i)]}}}
            for i in range(8)]


def test_reuse_only_within_turn_and_only_for_exact_queries(monkeypatch):
    chunks = _corpus()
    original = deepcopy(chunks)
    plain = BM25Retriever(chunks)
    cached = TurnBM25Retriever(chunks)
    calls = []
    search = BM25Retriever.search

    def spy(self, query, top_k=6):
        calls.append((query, top_k))
        return search(self, query, top_k)

    monkeypatch.setattr(BM25Retriever, "search", spy)
    first = cached.search("optical", 5)
    assert first == search(plain, "optical", 5) and len(first) == 5
    first[0]["meta"]["nested"]["keys"].append("contaminated")
    first[0]["score"] = -1
    first.pop()
    for depth in (2, 5, 7, 3):
        assert cached.search("optical", depth) == search(plain, "optical", depth)
    assert calls == [("optical", 5), ("optical", 7)]
    cached.search("Optical", 3)
    assert not cached.search("unrelated", 4)
    assert not cached.search("unrelated", 1)
    TurnBM25Retriever(chunks).search("optical", 2)
    assert calls[2:] == [("Optical", 3), ("unrelated", 4), ("optical", 2)]
    assert chunks == original


def test_large_or_excess_probes_are_not_kept():
    index = TurnBM25Retriever(_corpus())
    plain = BM25Retriever(_corpus())
    assert index.search("lenses", 130) == plain.search("lenses", 130)
    assert not index._rankings
    for i in range(32):
        q = f"imaging {i}"
        assert index.search(q, 4) == plain.search(q, 4)
    assert len(index._rankings) == 24
