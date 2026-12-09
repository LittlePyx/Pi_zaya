from __future__ import annotations

from pathlib import Path
import sqlite3
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

import api.main as api_main
from api.routers import maintenance as maintenance_router
from kb import maintenance as kb_maintenance
from kb.sqlite_maintenance import compact_sqlite_databases, inspect_sqlite_storage


def _fake_settings(tmp_path: Path) -> SimpleNamespace:
    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        db_dir=db_dir,
        chat_db_path=tmp_path / "chat.sqlite3",
        library_db_path=tmp_path / "library.sqlite3",
        user_issues_db_path=tmp_path / "user_issues.sqlite3",
        production=False,
        auto_backup_enabled=False,
    )


def _create_fragmented_db(path: Path) -> None:
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("CREATE TABLE payloads (id INTEGER PRIMARY KEY, body TEXT NOT NULL);")
        blob = "evidence-pack-" * 600
        conn.executemany("INSERT INTO payloads (body) VALUES (?);", [(blob,) for _ in range(80)])
        conn.commit()
        conn.execute("DELETE FROM payloads WHERE id > 2;")
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
    finally:
        conn.close()


def test_sqlite_storage_inspection_and_vacuum_compaction(monkeypatch, tmp_path: Path):
    settings = _fake_settings(tmp_path)
    _create_fragmented_db(settings.chat_db_path)

    before_storage = inspect_sqlite_storage(settings)
    chat_before = before_storage["databases"]["chat"]
    assert chat_before["exists"] is True
    assert chat_before["freelist_count"] > 0
    assert chat_before["reclaimable_bytes"] > 0

    dry = compact_sqlite_databases(settings, targets=["chat"], dry_run=True)
    assert dry["ok"] is True
    assert dry["status"] == "dry_run"
    assert dry["reclaimed_bytes"] > 0
    assert inspect_sqlite_storage(settings)["databases"]["chat"]["freelist_count"] == chat_before["freelist_count"]

    monkeypatch.setattr(kb_maintenance, "_restore_runtime_blockers", lambda: ["chat generation task is running"])
    blocked = compact_sqlite_databases(settings, targets=["chat"])
    assert blocked["ok"] is False
    assert blocked["status"] == "blocked"

    monkeypatch.setattr(kb_maintenance, "_restore_runtime_blockers", lambda: [])
    compacted = compact_sqlite_databases(settings, targets=["chat"])
    assert compacted["ok"] is True
    assert compacted["status"] == "compacted"
    assert compacted["reclaimed_bytes"] > 0
    assert compacted["items"][0]["after_freelist_count"] == 0
    assert compacted["items"][0]["after_bytes"] < compacted["items"][0]["before_bytes"]

    with pytest.raises(ValueError, match="unsupported database target"):
        compact_sqlite_databases(settings, targets=["unknown_db"])


def test_maintenance_storage_and_compact_routes(monkeypatch, tmp_path: Path):
    settings = _fake_settings(tmp_path)
    _create_fragmented_db(settings.chat_db_path)
    monkeypatch.setenv("KB_REQUIRE_AUTH", "0")
    monkeypatch.delenv("KB_ENABLE_INTERNAL_API", raising=False)
    monkeypatch.setattr(maintenance_router, "get_settings", lambda: settings)
    monkeypatch.setattr(kb_maintenance, "_restore_runtime_blockers", lambda: [])

    client = TestClient(api_main.app)
    assert client.get("/api/maintenance/storage").status_code == 404

    monkeypatch.setenv("KB_ENABLE_INTERNAL_API", "1")
    storage_res = client.get("/api/maintenance/storage")
    assert storage_res.status_code == 200
    assert storage_res.json()["databases"]["chat"]["reclaimable_bytes"] > 0

    invalid_res = client.post("/api/maintenance/databases/compact", json={"targets": ["bad"]})
    assert invalid_res.status_code == 400

    compact_res = client.post("/api/maintenance/databases/compact", json={"targets": ["chat"]})
    assert compact_res.status_code == 200
    assert compact_res.json()["status"] == "compacted"
    assert compact_res.json()["reclaimed_bytes"] > 0
