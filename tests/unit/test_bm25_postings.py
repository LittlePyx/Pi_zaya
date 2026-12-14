from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from rank_bm25 import BM25Okapi

from kb.bm25_postings import BM25Postings
from kb.retriever import BM25Retriever
from kb.tokenize import tokenize


def test_sparse_postings_match_okapi_scores_exactly_under_concurrent_mixed_queries():
    rng = random.Random(42)
    terms = ["w" + str(i) for i in range(232)] + ["测", "量", "rare", "5", "nm"]
    docs = [["common"] + rng.choices(terms, k=rng.randrange(2, 180)) for _ in range(799)]
    base = BM25Okapi(docs, k1=1.6, b=0.65)
    postings = BM25Postings(base)
    queries = [["common", "common"], ["missing"], [], ["w1", "w1", "w1", "common"], ["测", "量", "5", "nm"]]
    queries += [rng.choices(terms + ["missing"], k=rng.randrange(2, 40)) for _ in range(50)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for tokens, actual in zip(queries, pool.map(postings.scores, queries)):
            np.testing.assert_array_equal(actual, base.get_scores(tokens))


def test_postings_keep_table_weighting_unready_exclusions_and_original_ties():
    rows = [{"id": str(i), "text": "camera aperture field" if i % 19 == 0 else f"notes chapter {i}",
             "meta": {"source_path": "p.md"}} for i in range(710)]
    rows[2]["text"] = "camera aperture camera aperture"
    rows[2]["meta"]["evidence_ready"] = False
    rows[3].update(text="Vega camera aperture 75 mm", meta={
        "structured_kind": "table_row", "table_row_label": "Vega",
        "table_headers": ["Method", "Camera aperture"], "source_path": "p.md",
    })
    rows[10].update(text="aperture camera", meta={
        "structured_kind": "table_metric", "table_metric_label": "aperture", "source_path": "p.md",
    })
    retriever = BM25Retriever(rows)
    assert retriever._postings
    for query in ("camera", "What is the Vega camera aperture in the table?", "camera without table", "unavailable"):
        matches = retriever.search(query, top_k=750)
        assert all(h["id"] != "2" for h in matches)
        if query == "camera":
            assert [h["id"] for h in matches if h["text"] == "camera aperture field"][:3] == ["0", "19", "38"]
        postings, retriever._postings = retriever._postings, None
        assert retriever.search(query, top_k=750) == matches
        retriever._postings = postings


def test_half_corpus_and_negative_average_idf_still_work_on_large_indexes():
    rows = [{"id": i, "text": "common token " + ("on" if i % 2 else "off")} for i in range(700)]
    retriever = BM25Retriever(rows)
    assert retriever.search("common token")
    for phrase in ("on", "off", "common token"):
        expected = retriever._bm25.get_scores(tokenize(phrase))
        np.testing.assert_array_equal(retriever._postings.scores(tokenize(phrase)), expected)
    sparse = BM25Retriever([{"id": i, "text": "sensor" if i < 260 else f"ch{i}"} for i in range(520)])
    results = sparse.search("sensor", top_k=600)
    assert [h["id"] for h in results] == list(range(260))
    assert not sparse.search("sensor missing")
