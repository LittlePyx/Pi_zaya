"""Resolving a large library should not copy every chunk or skip ambiguous names."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os

import pytest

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


def test_retriever_reuses_only_lexical_positions_and_rechecks_current_aliases(monkeypatch):
    from kb.retriever import BM25Retriever

    a, b, link = "first/x.md", "second/x.md", "through/alias.md"
    rows = [_row(link, 1), _row(a, 2, title="Original"), _row(link, 3, doi="10.88/alias"),
            _row(b, 4, title="Another"), _row(a, 5, source_name="Study")]
    index = BM25Retriever(rows)
    monkeypatch.setattr(cache, "get_cached_retriever", lambda _: (index, len(rows), True))
    target = a
    monkeypatch.setattr(scope, "_canonical_source", lambda s: target if s == link else s)
    positions = index.source_positions
    monkeypatch.setattr(scope, "source_positions", lambda _: pytest.fail("Re-indexed the same snapshot"))

    def labels(name, selection=None):
        groups = cache.get_cached_source_groups("library", [name], selection)
        return [[r["meta"]["chunk_id"] for r in g] for g in groups]

    assert labels(a) == labels("Original") == labels("10.88/alias") == [[1, 2, 3, 5]]
    assert not labels("x.md")
    assert labels("Study", [{"sourcePath": link, "blockId": "3"}]) == [[3]]
    target = b
    assert labels(a) == labels("Study") == [[2, 5]]
    assert labels(b) == labels(link) == labels("10.88/alias") == [[1, 3, 4]]
    assert not labels(a, [{"sourcePath": link}])
    assert index.source_positions is positions


@pytest.mark.skipif(os.name != "nt", reason="Windows directory entry attributes")
def test_exact_ordinary_siblings_are_batched_but_missing_and_reparse_entries_are_resolved(tmp_path, monkeypatch):
    import stat
    from types import SimpleNamespace

    sources = [tmp_path / f"p{i:03}.md" for i in range(80)]
    for f in sources[:-1]:
        f.write_text(f.name, encoding="utf-8")
    names = [str(f) for f in sources]
    extra = [str(tmp_path / "P003.md"), str(tmp_path / "alias"), str(tmp_path / "X" / ".." / "p002.md")]
    with os.scandir(tmp_path) as scan:
        entries = list(scan)
    special = sources[1].name

    class Scan:
        def __enter__(self):
            redirect = SimpleNamespace(name=special, stat=lambda **kw: SimpleNamespace(
                st_mode=stat.S_IFREG, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT))
            return iter(redirect if e.name == special else e for e in entries)

        def __exit__(self, *args):
            pass

    calls = []
    resolve = scope._canonical_source
    expected = {v: resolve(v) for v in names + extra}
    target = names[4]

    def canonical(value):
        calls.append(value)
        return resolve(target if value == names[1] else value)

    monkeypatch.setattr(scope, "os", SimpleNamespace(name="nt", scandir=lambda folder: Scan()))
    monkeypatch.setattr(scope, "_canonical_source", canonical)
    for target in (names[4], names[5]):
        calls.clear()
        expected[names[1]] = resolve(target)
        assert scope._source_targets(names + extra) == expected
        assert set(calls) == {names[1], names[-1], *extra}

    def deny(parent):
        raise PermissionError("protected folder")

    monkeypatch.setattr(scope.os, "scandir", deny)
    calls.clear()
    assert scope._source_targets(names + extra) == expected
    assert set(calls) == set(names + extra)


def test_cached_row_positions_follow_link_redirection_between_queries(tmp_path):
    paths = [tmp_path / f"paper{i}.md" for i in range(75)]
    for path in paths:
        path.write_text(path.name, encoding="utf-8")
    link = tmp_path / "redirect.md"
    try:
        link.symlink_to(paths[1])
    except (OSError, NotImplementedError):
        pytest.skip("Cannot create a file symlink in this profile")
    rows = [_row(p, i) for i, p in enumerate([*paths, link])]
    index = scope.source_positions(rows)

    def resolve():
        groups = scope.scoped_source_groups(rows, [str(paths[1]), str(paths[2])], positions=index)
        return [[r["meta"]["chunk_id"] for r in g] for g in groups]

    assert resolve() == [[1, len(paths)], [2]]
    link.unlink()
    link.symlink_to(paths[2])
    assert resolve() == [[1], [2, len(paths)]]
