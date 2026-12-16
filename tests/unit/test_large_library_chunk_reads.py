"""The Windows reader may overlap open calls but never reorder the corpus."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from kb import store


def test_only_published_sources_reach_workers_and_slow_first_file_stays_first(monkeypatch, tmp_path):
    rows = {}
    docs = {}
    for n in reversed(range(67)):
        name = f"item{n:03d}"
        chunks = [{"text": f"{name} · {i} 中文", "meta": {"block_ids": [f"b{i}"]}} for i in range(3)]
        store.write_doc_chunks(tmp_path, name, chunks)
        rows[name] = [{**row, "id": f"{name}:{i}"} for i, row in enumerate(chunks)]
        docs[name] = {"index_status": "ready", "num_chunks": len(chunks)}
    docs["item064"]["index_status"] = "pending"
    docs["item065"]["num_chunks"] = 0
    docs.pop("item066")
    store.save_docs_index(tmp_path, docs)

    original = store._read_chunk_file
    second_read = threading.Event()
    opened = set()
    lock = threading.Lock()

    def slow_first(path):
        with lock:
            opened.add(path.stem)
        if path.stem == "item002":
            assert second_read.wait(timeout=10)
        if path.stem == "item003":
            second_read.set()
        rows, _ = original(path)
        return rows, 0.02

    monkeypatch.setattr(store, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(store, "_read_chunk_file", slow_first)
    chosen = sorted(rows)[:64]
    assert store.load_all_chunks(tmp_path) == [r for k in chosen for r in rows[k]]
    assert opened == set(chosen)
    assert store.load_all_chunks(tmp_path, include_non_ready=True) == [r for k in sorted(rows) for r in rows[k]]
    assert opened == set(rows)

    # Even in a large library, a single slow file is not enough to
    # parallelize warm, CPU-bound reads of the remaining documents.
    monkeypatch.setattr(store, "_read_chunk_file", lambda p: (original(p)[0], 0.02 if p.stem == "item001" else 0))
    monkeypatch.setattr(store, "_ordered_chunk_reads", lambda _: pytest.fail("Unexpected parallel reads"))
    assert store.load_all_chunks(tmp_path) == [r for k in chosen for r in rows[k]]


def test_parallel_errors_surface_in_file_order_and_in_flight_reads_finish(monkeypatch, tmp_path):
    first, second, third = (tmp_path / f"{k}.jsonl" for k in "abc")
    first.write_text("{invalid", encoding="utf-8")
    second.write_bytes(b"\xff")
    third.write_text('{"text":"still here"}\n', encoding="utf-8")
    started = threading.Event()
    finished = threading.Event()
    original = store._read_chunk_file

    def read(path):
        if path == first:
            assert started.wait(timeout=10)
        if path == second:
            started.set()
            try:
                return original(path)
            finally:
                finished.set()
        return original(path)

    monkeypatch.setattr(store, "_read_chunk_file", read)
    with pytest.raises(json.JSONDecodeError):
        store._ordered_chunk_reads([first, second, third])
    assert finished.is_set()
    with pytest.raises(UnicodeDecodeError):
        store._ordered_chunk_reads([second])
    first.unlink()
    assert store._ordered_chunk_reads([first, third]) == [{"text": "still here"}]


def test_concurrent_readers_keep_each_corpus_separate_even_with_identical_filenames(tmp_path):
    def fixture(folder: Path):
        folder.mkdir()
        paths = [folder / f"{i:04d}.jsonl" for i in range(40)]
        for i, path in enumerate(paths):
            line = json.dumps({"i": i, "source": folder.name})
            path.write_bytes(("\r\n" + line + "\r\n  \r\n" + line).encode())
        return paths

    a, b = (fixture(tmp_path / k) for k in ("A", "B"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(store._ordered_chunk_reads, [a, b, b, a]))
    for rows, key in zip(result, "ABBA"):
        assert rows == [{"i": i, "source": key} for i in range(40) for _ in range(2)]
    result[0][0]["source"] = "edited"
    assert result[3][0]["source"] == "A"
