from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import threading

import fitz
import pytest

from kb.converter import quality_page_text as reads


def _paper(path, title="Sample text"):
    with fitz.open() as doc:
        for i in (1, 2):
            doc.new_page().insert_text((50, 50), f"{title} {i}")
        doc.save(path)
    return path


@pytest.fixture
def source(tmp_path, monkeypatch):
    calls = []
    original = reads.get_pdf_text

    def capture(page, mode):
        calls.append((threading.get_ident(), page.number, mode))
        return original(page, mode)

    monkeypatch.setattr(reads, "get_pdf_text", capture)
    return _paper(tmp_path / "paper.pdf"), calls


@reads.reuse_quality_text
def _scope(operation, *, source_pdf_path=None):
    return operation()


def _read(path, page=0):
    with fitz.open(path) as doc:
        return reads.quality_page_text(doc[page])


def test_pages_are_read_once_across_fresh_handles_only_inside_one_explicit_pass(source, tmp_path):
    path, calls = source
    other = _paper(tmp_path / "other.pdf", "Different")

    def check():
        for _ in range(2):
            assert "Sample text 1" in _read(path)
            assert "Sample text 2" in _read(path, 1)
            assert "Different 1" in _read(other)

    _scope(check, source_pdf_path=str(path))
    assert len(calls) == 4
    calls.clear()
    _scope(check)
    assert len(calls) == 6
    calls.clear()
    _scope(check, source_pdf_path=path)
    assert len(calls) == 4
    _read(path)
    assert len(calls) == 5


def test_parallel_passes_do_not_share_cached_paper_content(source):
    path, calls = source
    barrier = threading.Barrier(2)

    def worker():
        assert _read(path) == _read(path)
        barrier.wait(timeout=10)
        assert _read(path) == _read(path)

    with ThreadPoolExecutor(2) as pool:
        tasks = [pool.submit(_scope, worker, source_pdf_path=path) for _ in range(2)]
        for task in tasks:
            task.result(timeout=20)
    assert len(calls) == len({r[0] for r in calls}) == 2


def test_nested_operation_and_errors_release_only_their_own_snapshot(source):
    path, calls = source

    def fail():
        assert _read(path) == _read(path)
        raise RuntimeError("stop")

    def check():
        _read(path)
        with pytest.raises(RuntimeError, match="stop"):
            _scope(fail, source_pdf_path=path)
        _read(path)

    _scope(check, source_pdf_path=path)
    assert len(calls) == 2
    with pytest.raises(RuntimeError, match="stop"):
        _scope(fail, source_pdf_path=path)
    _read(path)
    assert len(calls) == 4


def test_source_change_disables_reuse_even_after_rollback(source):
    path, calls = source

    def check():
        before = path.stat()
        _read(path)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
        _read(path)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        _read(path)
        _read(path)

    _scope(check, source_pdf_path=path)
    assert len(calls) == 4


def test_file_replacement_and_unsaved_changes_cannot_reuse_old_text(source, tmp_path):
    path, calls = source

    def check():
        old = _read(path)
        with fitz.open(path) as doc:
            doc[0].insert_text((85, 100), "Extra")
            assert "Extra" in reads.quality_page_text(doc[0])
        assert _read(path) == old
        _paper(tmp_path / "new.pdf", "New content").replace(path)
        assert "New content" in _read(path)
        assert "New content" in _read(path)

    _scope(check, source_pdf_path=path)
    assert len(calls) == 4


@pytest.mark.parametrize("setting", ["_MAX_TEXT_BYTES", "_MAX_PAGES"])
def test_limits_bypass_reuse_without_dropping_text(source, monkeypatch, setting):
    path, calls = source
    monkeypatch.setattr(reads, setting, 0)
    assert _scope(lambda: _read(path) == _read(path), source_pdf_path=path)
    assert len(calls) == 2
