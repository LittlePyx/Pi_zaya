"""Resolving a large library should not copy every chunk or skip ambiguous names."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from kb import retrieval_source_scope as scope
from kb import retriever_cache as cache
from kb.quarantined_page_disclosure import collect_excluded_page_sources
from kb.store import save_docs_index, write_doc_chunks


def _row(path, number, **extra):
    return {"text": "Detector calibration", "meta": {
        "source_path": str(path), "chunk_id": number, "block_ids": [str(number)], **extra,
    }}


def test_no_path_work_for_healthy_library_and_only_suspects_for_full_paths(monkeypatch, tmp_path):
    paths = [str(tmp_path / str(i) / "same.md") for i in range(151)]
    docs = {str(i): {"path": path, "index_status": "ready", "quality_gate": {"evidence_unreliable_pages": []}}
            for i, path in enumerate(paths)}
    save_docs_index(tmp_path, docs)
    calls = []
    monkeypatch.setattr(scope, "_canonical_source", lambda s: calls.append(s) or scope.source_path_key(s))

    def warnings(answer):
        return collect_excluded_page_sources(
            db_dir=tmp_path, hits=[_row(path, i) for i, path in enumerate(paths[:3])], answer=answer,
        )

    assert warnings("See [1, 2].") == [] and not calls
    docs["1"]["quality_gate"]["evidence_unreliable_pages"] = [19]
    docs["2"]["index_status"] = "quality_degraded"
    write_doc_chunks(tmp_path, "2", [_row(paths[2], 2, page_start=30, evidence_ready=False)])
    save_docs_index(tmp_path, docs)
    assert [v["excluded_pages"] for v in warnings("See [1, 2, 3].")] == [[19], [30]]
    assert sorted(calls) == sorted(paths[:3])
    calls.clear()
    assert not warnings("See [1].")
    assert sorted(calls) == sorted(paths[:3])
    docs["1"]["quality_gate"]["evidence_unreliable_pages"] = [18]
    save_docs_index(tmp_path, docs)
    assert warnings("See [2].")[0]["excluded_pages"] == [18]


def test_alias_disclosure_still_checks_healthy_namesakes_and_doi(tmp_path):
    docs = {
        "a": {"path": "a/range.md", "doi": "10.555/abc", "title": "Temperature limits"},
        "b": {"path": "b/range.md", "doi": "10.555/ABC", "title": "Temperature limits",
              "quality_gate": {"evidence_unreliable_pages": [8]}},
    }
    save_docs_index(tmp_path, docs)

    def warnings(label):
        return collect_excluded_page_sources(db_dir=tmp_path, scope_context={"current_source_name": label})

    for label in ("range", "range.pdf", "range.md", "Temperature limits", "10.555/abc"):
        assert not warnings(label)
    assert warnings("b/range.md")[0]["excluded_pages"] == [8]
    save_docs_index(tmp_path, {"b": docs["b"]})
    assert warnings("10.555/abc")[0]["excluded_pages"] == [8]


def test_large_path_sets_follow_current_targets_and_keep_interleaved_order(monkeypatch):
    first, link, second = "a/p.md", "link/p.md", "b/p.md"
    rows = [_row(path, i) for i, path in enumerate([link, second, first, link, first])]
    rows.extend(_row(f"other/{n}.md", n) for n in range(110))
    target = first

    def resolve(path):
        return target if path == link else path

    monkeypatch.setattr(scope, "_canonical_source", resolve)

    def ranks(path):
        groups = scope.scoped_source_groups(rows, [path, path])
        return [[r["meta"]["chunk_id"] for r in group] for group in groups]

    assert not ranks("p.md")
    assert ranks(first) == [[0, 2, 3, 4]]
    target = second
    assert ranks(first) == [[2, 4]]
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(ranks, [first, second, link])) == [[[2, 4]], [[0, 1, 3]], [[0, 1, 3]]]


def test_selected_rows_are_isolated_and_other_chunk_payloads_are_never_copied(monkeypatch, tmp_path):
    class Unselected:
        def __deepcopy__(self, memo):
            raise AssertionError("Should not copy another document")

    a, b = "a/same.md", "b/same.md"
    rows = [_row(a, 1), _row(a, 2), _row(b, 3, unused=Unselected())]
    index = type("Index", (), {"_chunks": rows})()
    monkeypatch.setattr(cache, "get_cached_retriever", lambda _: (index, 3, True))
    selection = [{"sourcePath": a, "blockId": "2"}]
    assert cache.get_cached_source_groups(tmp_path, ["same.md"]) == []
    assert cache.get_cached_source_groups(tmp_path, [b], selection) == []
    hit, = cache.get_cached_source_groups(tmp_path, [a], selection)[0]
    assert hit["meta"]["chunk_id"] == 2
    hit["meta"]["block_ids"].clear()
    assert rows[1]["meta"]["block_ids"] == ["2"]
