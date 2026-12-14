from __future__ import annotations

from kb.retriever import BM25Retriever


def test_adding_unrelated_pages_cannot_erase_a_half_corpus_exact_match():
    pages = [{"id": n, "text": f"Sensor calibration for device {n} under the nominal condition."} for n in range(4)]
    extra = [{"id": n + 4, "text": "Independent appendix without instrument data."} for n in range(5)]
    for count in (3, 4, 5):
        index = BM25Retriever(pages + extra[:count])
        query = "What was the sensor calibration for each device under the nominal condition?"
        assert {row["id"] for row in index.search(query, top_k=4)} == {0, 1, 2, 3}
    index = BM25Retriever(pages + extra[:4])
    before = dict(index._bm25.idf)
    assert before["calibration"] == 0
    assert not index.search("What was the unknown spectrometer?")
    assert not index.search("What was the calibration for the unknown spectrometer?")
    assert not index.search("sensor 742 calibration")
    assert not index.search("nonsense")
    assert len(index.search("calibration", top_k=8)) == 4
    assert index._bm25.idf == before


def test_half_corpus_recovery_keeps_exclusions_and_positive_scores_across_threads():
    from concurrent.futures import ThreadPoolExecutor

    from kb.tokenize import tokenize

    index = BM25Retriever([
        {"id": "poor", "text": "sensor calibration calibration", "meta": {"evidence_ready": False}},
        {"id": "ready", "text": "sensor calibration amber"},
        {"id": "other", "text": "sapphire diamond"},
        {"id": "noise", "text": "violet basalt"},
    ])
    mixed = "calibration amber"
    normal = index._bm25.get_scores(tokenize(mixed))[1]
    assert normal > 0
    queries = ["calibration", mixed, "unknown", "sensor"] * 8
    with ThreadPoolExecutor(max_workers=4) as pool:
        for q, hits in zip(queries, pool.map(index.search, queries)):
            if q == mixed:
                assert hits[0]["id"] == "ready" and hits[0]["score"] == normal
            else:
                assert [row["id"] for row in hits] == ([] if q == "unknown" else ["ready"])


def test_half_corpus_chinese_needs_adjacent_characters_and_empty_tokens_are_inert():
    index = BM25Retriever([
        {"id": 1, "text": "光强测量条件"}, {"id": 2, "text": "光谱增强峰"},
        {"id": 3, "text": "没有字母"}, {"id": 4, "text": "不同样本"},
    ])
    assert [h["id"] for h in index.search("光强")] == [1]
    assert [h["id"] for h in index.search("请问光强是多少？")] == [1]
    assert not index.search("光强变化")
    assert not index.search("光学")
    empty = BM25Retriever([{"text": "!!!"}, {"text": "…"}])
    assert empty.is_empty and not empty.search("anything")


def test_half_corpus_fallback_cannot_fuse_partial_matches_from_distinct_passages():
    index = BM25Retriever([
        {"id": 1, "text": "nominal sensor gain"},
        {"id": 2, "text": "sensor accuracy"},
        {"id": 3, "text": "amplifier gain"},
        {"id": 4, "text": "unrelated appendix"},
    ])
    assert [h["id"] for h in index.search("sensor gain")] == [1]
    assert not index.search("sensor gain stability")


def test_retriever_excludes_chunks_marked_unreliable_for_evidence() -> None:
    retriever = BM25Retriever(
        [
            {
                "id": "damaged",
                "text": "photon imaging reconstruction advantage advantage advantage",
                "meta": {"evidence_ready": False, "page_start": 10},
            },
            {
                "id": "clean",
                "text": "photon imaging reconstruction provides robust evidence",
                "meta": {"evidence_ready": True, "page_start": 11},
            },
            {"id": "other-1", "text": "spectral calibration workflow", "meta": {}},
            {"id": "other-2", "text": "detector noise measurement", "meta": {}},
            {"id": "other-3", "text": "optical alignment protocol", "meta": {}},
        ]
    )

    hits = retriever.search("photon imaging reconstruction advantage", top_k=5)

    assert hits[0]["id"] == "clean"
    assert all(hit["id"] != "damaged" for hit in hits)
