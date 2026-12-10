from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace
import zipfile
from pathlib import Path

import fitz
import pytest
from fastapi import HTTPException

from api.upload_limits import ensure_pdf_upload
from kb.pdf_guard import inspect_pdf_ingestability
from kb.workspace_backup import (
    create_safe_workspace_backup_zip,
    sanitize_user_prefs_for_backup,
)


def _make_valid_pdf_bytes(*, user_pw: str = "", owner_pw: str = "") -> bytes:
    doc = fitz.open()
    try:
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 100), "Single-pixel imaging compressive sensing paper")
        if user_pw or owner_pw:
            return doc.tobytes(
                encryption=fitz.PDF_ENCRYPT_AES_256,
                user_pw=user_pw,
                owner_pw=owner_pw or user_pw,
                permissions=fitz.PDF_PERM_PRINT,
            )
        return doc.tobytes()
    finally:
        doc.close()


def test_pdf_guard_accepts_valid_and_owner_restricted_pdfs_and_short_test_stubs():
    # Short synthetic test stubs used across legacy API sanity suites remain accepted
    ok, code, _msg = inspect_pdf_ingestability(b"%PDF-1.4 demo")
    assert ok is True
    assert code == ""

    valid_bytes = _make_valid_pdf_bytes()
    assert len(valid_bytes) >= 256
    ok, code, _msg = inspect_pdf_ingestability(valid_bytes)
    assert ok is True
    assert code == ""
    ensure_pdf_upload(valid_bytes, file_name="paper.pdf", content_type="application/pdf")

    # Publisher owner-only permission flags (empty user password) must NOT be falsely blocked
    owner_only_bytes = _make_valid_pdf_bytes(user_pw="", owner_pw="publisher-owner-lock")
    ok_owner, code_owner, _ = inspect_pdf_ingestability(owner_only_bytes)
    assert ok_owner is True
    assert code_owner == ""


def test_pdf_guard_blocks_user_password_encrypted_and_corrupted_pdfs():
    encrypted_bytes = _make_valid_pdf_bytes(user_pw="reader-secret-123", owner_pw="owner-secret-456")
    ok_enc, code_enc, msg_enc = inspect_pdf_ingestability(encrypted_bytes)
    assert ok_enc is False
    assert code_enc == "encrypted_pdf"
    assert "encrypted_pdf" in msg_enc

    with pytest.raises(HTTPException) as exc_enc:
        ensure_pdf_upload(encrypted_bytes, file_name="locked.pdf", content_type="application/pdf")
    assert exc_enc.value.status_code == 400
    assert "encrypted_pdf" in str(exc_enc.value.detail)

    corrupted_bytes = b"%PDF-1.7\n" + (b"corrupted-truncated-stream-without-xref-" * 8)
    assert len(corrupted_bytes) >= 128
    ok_bad, code_bad, msg_bad = inspect_pdf_ingestability(corrupted_bytes)
    assert ok_bad is False
    assert code_bad == "corrupted_pdf"
    assert "corrupted_pdf" in msg_bad

    with pytest.raises(HTTPException) as exc_bad:
        ensure_pdf_upload(corrupted_bytes, file_name="broken.pdf", content_type="application/pdf")
    assert exc_bad.value.status_code == 400
    assert "corrupted_pdf" in str(exc_bad.value.detail)


def test_workspace_backup_snapshots_wal_sqlite_and_strips_all_secrets(tmp_path: Path):
    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True)
    (db_dir / "docs.json").write_text(json.dumps({"doc_count": 3}), encoding="utf-8")

    chat_db = tmp_path / "chat.sqlite3"
    lib_db = tmp_path / "library.sqlite3"

    chat_conn = sqlite3.connect(str(chat_db))
    chat_conn.execute("PRAGMA journal_mode=WAL;")
    chat_conn.execute("CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT)")
    chat_conn.execute("INSERT INTO conversations VALUES ('c1', 'Compressive Imaging Notes')")
    chat_conn.commit()

    lib_conn = sqlite3.connect(str(lib_db))
    lib_conn.execute("PRAGMA journal_mode=WAL;")
    lib_conn.execute("CREATE TABLE papers (sha1 TEXT PRIMARY KEY, title TEXT)")
    lib_conn.execute("INSERT INTO papers VALUES ('abc123', 'Duarte 2008 Single-Pixel Imaging')")
    lib_conn.commit()

    prefs_file = tmp_path / "user_prefs.json"
    prefs_file.write_text(
        json.dumps(
            {
                "theme": "dark",
                "ui_locale": "zh",
                "top_k": 8,
                "text_model": "deepseek-v4-flash",
                "text_api_key": "dpapi:v1:AQAAANCMnd8BFdERjHoAwE/Cl+sBAAAA",
                "vision_api_key": "sk-live-super-secret-key-9876543210",
                "web_search_api_key": "sk-web-secret-abcdef1234567890",
                "quality_data_client_id": "client-uuid-secret",
                "custom_nested": {
                    "keep_flag": True,
                    "bearer_token": "secret-bearer-xyz",
                },
            }
        ),
        encoding="utf-8",
    )

    fake_settings = SimpleNamespace(
        db_dir=db_dir,
        chat_db_path=chat_db,
        library_db_path=lib_db,
    )

    try:
        sanitized = sanitize_user_prefs_for_backup(json.loads(prefs_file.read_text(encoding="utf-8")))
        assert sanitized["theme"] == "dark"
        assert sanitized["top_k"] == 8
        assert "text_api_key" not in sanitized
        assert "vision_api_key" not in sanitized
        assert "web_search_api_key" not in sanitized
        assert "quality_data_client_id" not in sanitized
        assert sanitized["custom_nested"] == {"keep_flag": True}

        zip_path, download_name = create_safe_workspace_backup_zip(
            fake_settings,  # type: ignore[arg-type]
            prefs_path=prefs_file,
            output_dir=tmp_path / "exports",
        )
        assert zip_path.exists()
        assert download_name.startswith("Pi_zaya-workspace-backup-")
        assert download_name.endswith(".zip")

        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            assert "databases/chat.sqlite3" in names
            assert "databases/library.sqlite3" in names
            assert "config/user_prefs.sanitized.json" in names
            assert "db/docs.json" in names
            assert "backup_manifest.json" in names

            for member in names:
                raw_text = zf.read(member).decode("utf-8", errors="ignore")
                assert "dpapi:v1:" not in raw_text
                assert "sk-live-super-secret" not in raw_text
                assert "sk-web-secret" not in raw_text
                assert "client-uuid-secret" not in raw_text
                assert "secret-bearer-xyz" not in raw_text

            manifest = json.loads(zf.read("backup_manifest.json").decode("utf-8"))
            assert manifest["secrets_stripped"] is True

            extracted_chat = tmp_path / "restored_chat.sqlite3"
            extracted_chat.write_bytes(zf.read("databases/chat.sqlite3"))
            verify_conn = sqlite3.connect(str(extracted_chat))
            try:
                rows = verify_conn.execute("SELECT id, title FROM conversations").fetchall()
                assert rows == [("c1", "Compressive Imaging Notes")]
            finally:
                verify_conn.close()
    finally:
        chat_conn.close()
        lib_conn.close()
