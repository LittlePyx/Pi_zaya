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


def test_streamed_frequencies_and_idf_match_the_reference_and_do_not_pool_across_libraries():
    from kb.bm25_postings import build_okapi

    rng = random.Random(758)
    words = ["气温", "原文", "A1", "ā", "π"] + ["repeated-token-" + str(i) for i in range(170)]
    docs = [[], [], *[rng.choices(words, k=rng.randrange(37)) for _ in range(707)], []]
    expected = BM25Okapi(docs)
    for large in [True, False]:
        actual = build_okapi((list(row) for row in docs), large=large)
        for key in ("doc_len", "avgdl", "corpus_size", "doc_freqs", "idf", "average_idf"):
            assert getattr(actual, key) == getattr(expected, key)
        assert list(actual.idf) == list(expected.idf)
        for tokens in (words[8:15] * 3, words[:9], ["absent"], [], words[15:]):
            np.testing.assert_array_equal(BM25Postings(actual).scores(tokens), expected.get_scores(tokens))
        assert build_okapi(([] for _ in range(605)), large=large) is None
    first, second = [build_okapi(([str(i) + "-a-long-token" for i in range(2)] for _ in range(2)), large=True)
                     for _ in range(2)]
    assert next(iter(first.doc_freqs[0])) is next(iter(first.doc_freqs[1]))
    assert next(iter(first.doc_freqs[0])) is not next(iter(second.doc_freqs[0]))


def test_bounded_sort_is_bit_for_bit_stable_for_ties_negative_and_unavailable_rows():
    from kb.bm25_postings import stable_top_indices

    rng = np.random.default_rng(555)
    for size in [0, 1, 2047, 2048, 44566]:
        for scores in [rng.normal(size=size), rng.integers(-3, 4, size=size).astype(float), np.zeros(size),
                       np.full(size, -np.inf)]:
            scores[::13] = -np.inf
            before = scores.copy()
            for count in [0, 1, 6, 90, size // 8, size + 1]:
                expected = np.argsort(-scores, kind="stable")[:max(1, count)].tolist()
                assert stable_top_indices(scores, count) == expected
            np.testing.assert_array_equal(scores, before)
    scores = np.tile([np.nan, np.inf, -np.inf, -0., 3.1, 0., 3.1], 1500)
    assert stable_top_indices(scores, 50) == np.argsort(-scores, kind="stable")[:50].tolist()


def test_bulk_ascii_case_conversion_keeps_compatibility_forms_and_cjk_bigrams():
    assert tokenize("Alpha_42 B2", bigram_cjk=True) == ["alpha_42", "b2"]
    assert tokenize("İ Aﬃnity X₂ Ｔｅｓｔ Ａ１２") == ["affinity", "x2", "test", "a12"]
    assert tokenize("原文 A 核验", bigram_cjk=True) == ["原", "文", "a", "核", "验", "原文", "核验"]
