from __future__ import annotations

import os
from types import SimpleNamespace

from api.routers import references
from kb.reader_doc_cache import clear_reader_doc_cache


def test_reader_rechecks_source_when_an_edit_preserves_size_and_mtime(tmp_path, monkeypatch):
    path = tmp_path / "Detector.md"
    path.write_text("A response was measured at low power.", encoding="utf-8")
    stat = path.stat()
    settings = SimpleNamespace(db_dir=tmp_path, library_db_path=tmp_path / "library.sqlite3")
    monkeypatch.setattr(references, "_reference_asset_roots", lambda: [tmp_path])
    monkeypatch.setattr(references, "get_settings", lambda: settings)
    calls = []
    monkeypatch.setattr(references, "_reader_reference_cite_details", lambda *a, **kw: calls.append(a[0]) or [])
    request = references.ReaderDocBody(source_path=str(path))
    clear_reader_doc_cache()
    first = references.get_reader_doc(request)
    assert references.get_reader_doc(request) == first
    assert len(calls) == 1
    path.write_text(first["markdown"].replace("low", "max"), encoding="utf-8")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert stat.st_size == path.stat().st_size and stat.st_mtime_ns == path.stat().st_mtime_ns
    updated = references.get_reader_doc(request)
    assert "max power" in updated["markdown"] and "max power" in updated["blocks"][0]["raw_text"]
    assert updated["doc_hash"] != first["doc_hash"] and len(calls) == 2
    assert references.get_reader_doc(request) == updated and len(calls) == 2
