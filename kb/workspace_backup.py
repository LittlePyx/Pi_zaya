from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import tempfile
import time
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.request import pathname2url

from kb.config import Settings
from kb.dpapi_secrets import DPAPI_PREFIX, SECRET_PREF_KEYS
from kb.prefs import PREFS_LOCK, resolve_prefs_path
from kb.sqlite_maintenance import prune_chat_sqlite_render_caches
from kb.version import read_app_version

_SENSITIVE_KEY_RE = re.compile(
    r"(?:^|[_.-])("
    r"api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password|passphrase|"
    r"authorization|cookie|credential|private[_-]?key|client[_-]?secret|quality[_-]?data[_-]?client[_-]?id"
    r")(?:$|[_.-])",
    flags=re.IGNORECASE,
)
_INLINE_SECRET_VALUE_RE = re.compile(
    r"\b(?:sk|pk|ghp|github_pat|xoxb|xoxp|ya29|AIza)[A-Za-z0-9_.\-]{10,}\b"
)
_MAX_INDEX_JSON_BYTES = 25 * 1024 * 1024


def _readonly_sqlite_uri(path: Path) -> str:
    url_path = pathname2url(str(path.resolve()))
    return f"file:{url_path}?mode=ro"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sanitize_user_prefs_for_backup(raw_prefs: Mapping[str, Any] | None) -> dict[str, Any]:
    """
    Return a secret-free copy of `user_prefs.json` safe for portable local backup/export.
    Strips all known secret preference keys, DPAPI ciphertext blobs, and bearer/sk-* tokens.
    """
    if not isinstance(raw_prefs, Mapping):
        return {}
    clean: dict[str, Any] = {}
    for raw_key, raw_val in raw_prefs.items():
        key = str(raw_key or "").strip()
        if not key:
            continue
        low = key.lower()
        if key in SECRET_PREF_KEYS or low in {k.lower() for k in SECRET_PREF_KEYS}:
            continue
        if _SENSITIVE_KEY_RE.search(low):
            continue
        if isinstance(raw_val, str):
            trimmed = raw_val.strip()
            if trimmed.startswith(DPAPI_PREFIX) or _INLINE_SECRET_VALUE_RE.search(trimmed):
                continue
        elif isinstance(raw_val, Mapping):
            clean[key] = sanitize_user_prefs_for_backup(raw_val)
            continue
        clean[key] = raw_val
    return clean


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_sqlite_snapshot_to_zip(
    zf: zipfile.ZipFile,
    *,
    src_path: Path,
    arc_name: str,
    prune_chat_caches: bool = False,
) -> dict[str, Any] | None:
    if not src_path.exists() or not src_path.is_file():
        return None
    with tempfile.TemporaryDirectory(prefix="pizaya_sqlsnap_") as tmp_dir:
        snap_path = Path(tmp_dir) / src_path.name
        src_conn = sqlite3.connect(_readonly_sqlite_uri(src_path), uri=True, timeout=15.0)
        dst_conn = sqlite3.connect(str(snap_path), timeout=30.0)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()
        if prune_chat_caches:
            compact_conn = sqlite3.connect(str(snap_path), timeout=30.0, isolation_level=None)
            try:
                prune_chat_sqlite_render_caches(compact_conn)
                compact_conn.execute("VACUUM;")
            except sqlite3.Error:
                pass
            finally:
                compact_conn.close()
        size_bytes = int(snap_path.stat().st_size)
        sha256 = _sha256_file(snap_path)
        zf.write(snap_path, arcname=arc_name)
        return {
            "archive_path": arc_name,
            "size_bytes": size_bytes,
            "sha256": sha256,
        }


def create_safe_workspace_backup_zip(
    settings: Settings,
    *,
    prefs_path: Path | None = None,
    output_dir: Path | None = None,
    prune_ephemeral_caches: bool = True,
) -> tuple[Path, str]:
    """
    Build a WAL-consistent, secret-stripped `.zip` backup containing:
    - `databases/chat.sqlite3` (conversations, messages, research briefs, evidence matrices, notes)
    - `databases/library.sqlite3` (library metadata, tags, reading statuses, citation records)
    - `config/user_prefs.sanitized.json` (UI preferences with all API keys & DPAPI secrets stripped)
    - `db/docs.json` & `db/references_index.json` (when present and <= 25 MB)
    - `backup_manifest.json` (version, timestamp, SHA256 checksums, `secrets_stripped: true`)

    Returns `(zip_path, suggested_download_filename)`.
    """
    db_dir = Path(getattr(settings, "db_dir", Path.cwd() / "db")).expanduser().resolve()
    chat_path = Path(getattr(settings, "chat_db_path", db_dir.parent / "chat.sqlite3")).expanduser().resolve()
    library_path = Path(getattr(settings, "library_db_path", db_dir.parent / "library.sqlite3")).expanduser().resolve()
    active_prefs_path = resolve_prefs_path(prefs_path)

    raw_prefs: dict[str, Any] = {}
    with PREFS_LOCK:
        if active_prefs_path.exists() and active_prefs_path.is_file():
            try:
                loaded = json.loads(active_prefs_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw_prefs = loaded
            except Exception:
                raw_prefs = {}

    sanitized_prefs = sanitize_user_prefs_for_backup(raw_prefs)
    prefs_bytes = json.dumps(sanitized_prefs, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")

    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    download_name = f"Pi_zaya-workspace-backup-{stamp}.zip"

    target_dir = Path(output_dir).expanduser().resolve() if output_dir else Path(tempfile.gettempdir()).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    fd_file = tempfile.NamedTemporaryFile(
        prefix=f"Pi_zaya-workspace-backup-{stamp}-",
        suffix=".zip",
        dir=str(target_dir),
        delete=False,
    )
    fd_file.close()
    zip_path = Path(fd_file.name)

    manifest_files: list[dict[str, Any]] = []

    try:
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arc_name, db_file, is_chat_db in (
                ("databases/chat.sqlite3", chat_path, True),
                ("databases/library.sqlite3", library_path, False),
            ):
                entry = _write_sqlite_snapshot_to_zip(
                    zf,
                    src_path=db_file,
                    arc_name=arc_name,
                    prune_chat_caches=bool(prune_ephemeral_caches and is_chat_db),
                )
                if entry is not None:
                    manifest_files.append(entry)

            zf.writestr("config/user_prefs.sanitized.json", prefs_bytes)
            manifest_files.append(
                {
                    "archive_path": "config/user_prefs.sanitized.json",
                    "size_bytes": len(prefs_bytes),
                    "sha256": _sha256_bytes(prefs_bytes),
                }
            )

            for index_name in ("docs.json", "references_index.json"):
                candidate = db_dir / index_name
                if candidate.exists() and candidate.is_file():
                    try:
                        size = candidate.stat().st_size
                        if 0 < size <= _MAX_INDEX_JSON_BYTES:
                            idx_bytes = candidate.read_bytes()
                            arc_idx = f"db/{index_name}"
                            zf.writestr(arc_idx, idx_bytes)
                            manifest_files.append(
                                {
                                    "archive_path": arc_idx,
                                    "size_bytes": len(idx_bytes),
                                    "sha256": _sha256_bytes(idx_bytes),
                                }
                            )
                    except OSError:
                        pass

            manifest = {
                "format": "pi_zaya_workspace_backup_v1",
                "app_version": read_app_version(),
                "created_at": time.time(),
                "created_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "secrets_stripped": True,
                "ephemeral_caches_pruned": bool(prune_ephemeral_caches),
                "files": manifest_files,
            }
            zf.writestr(
                "backup_manifest.json",
                json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
            )
    except Exception:
        try:
            zip_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return zip_path, download_name
