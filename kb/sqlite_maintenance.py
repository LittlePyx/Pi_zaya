from __future__ import annotations

from pathlib import Path
import sqlite3
import threading
from typing import Any
from urllib.request import pathname2url

from kb.config import Settings

ALLOWED_SQLITE_TARGETS = ("chat", "library", "user_issues")
_COMPACT_LOCK = threading.Lock()


def _resolve_target_paths(settings: Settings) -> dict[str, Path]:
    db_dir = Path(getattr(settings, "db_dir", Path.cwd() / "db")).expanduser().resolve()
    chat_path = Path(getattr(settings, "chat_db_path", db_dir.parent / "chat.sqlite3")).expanduser().resolve()
    library_path = Path(getattr(settings, "library_db_path", db_dir.parent / "library.sqlite3")).expanduser().resolve()
    configured_issues = getattr(settings, "user_issues_db_path", None)
    issues_path = (
        Path(configured_issues).expanduser().resolve()
        if configured_issues
        else (db_dir.parent / "user_issues.sqlite3").resolve()
    )
    return {
        "chat": chat_path,
        "library": library_path,
        "user_issues": issues_path,
    }


def _safe_file_size(path: Path) -> int:
    try:
        return int(path.stat().st_size) if path.exists() and path.is_file() else 0
    except OSError:
        return 0


def _readonly_sqlite_uri(path: Path) -> str:
    url_path = pathname2url(str(path.resolve()))
    return f"file:{url_path}?mode=ro"


def inspect_sqlite_file(path: Path, *, name: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return {
            "name": name,
            "exists": False,
            "size_bytes": 0,
            "wal_size_bytes": 0,
            "shm_size_bytes": 0,
            "total_disk_bytes": 0,
            "page_size": 0,
            "page_count": 0,
            "freelist_count": 0,
            "reclaimable_bytes": 0,
            "fragmentation_ratio": 0.0,
        }

    size_bytes = _safe_file_size(p)
    wal_size = _safe_file_size(p.with_name(f"{p.name}-wal"))
    shm_size = _safe_file_size(p.with_name(f"{p.name}-shm"))
    total_disk = size_bytes + wal_size + shm_size
    page_size = 0
    page_count = 0
    freelist_count = 0
    error = ""
    try:
        conn = sqlite3.connect(_readonly_sqlite_uri(p), uri=True, timeout=3.0)
        try:
            page_size = int((conn.execute("PRAGMA page_size").fetchone() or [0])[0] or 0)
            page_count = int((conn.execute("PRAGMA page_count").fetchone() or [0])[0] or 0)
            freelist_count = int((conn.execute("PRAGMA freelist_count").fetchone() or [0])[0] or 0)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        error = str(exc)[:200]

    reclaimable = max(0, freelist_count * page_size) + wal_size
    frag_ratio = round(freelist_count / page_count, 4) if page_count > 0 else 0.0
    payload: dict[str, Any] = {
        "name": name,
        "exists": True,
        "size_bytes": size_bytes,
        "wal_size_bytes": wal_size,
        "shm_size_bytes": shm_size,
        "total_disk_bytes": total_disk,
        "page_size": page_size,
        "page_count": page_count,
        "freelist_count": freelist_count,
        "reclaimable_bytes": reclaimable,
        "fragmentation_ratio": frag_ratio,
    }
    if error:
        payload["error"] = error
    return payload


def inspect_sqlite_storage(settings: Settings) -> dict[str, Any]:
    targets = _resolve_target_paths(settings)
    databases = {name: inspect_sqlite_file(path, name=name) for name, path in targets.items()}
    total_disk = sum(int(item.get("total_disk_bytes") or 0) for item in databases.values())
    total_reclaimable = sum(int(item.get("reclaimable_bytes") or 0) for item in databases.values())
    return {
        "total_disk_bytes": total_disk,
        "total_reclaimable_bytes": total_reclaimable,
        "databases": databases,
    }


def compact_sqlite_databases(
    settings: Settings,
    *,
    targets: list[str] | None = None,
    dry_run: bool = False,
    create_backup: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    from kb.maintenance import _restore_runtime_blockers, create_backup_archive

    target_paths = _resolve_target_paths(settings)
    requested = [str(item or "").strip().lower() for item in (targets or list(ALLOWED_SQLITE_TARGETS)) if str(item or "").strip()]
    invalid = [item for item in requested if item not in ALLOWED_SQLITE_TARGETS]
    if invalid:
        raise ValueError(f"unsupported database target(s): {', '.join(sorted(set(invalid)))}")
    selected = list(dict.fromkeys(requested)) or list(ALLOWED_SQLITE_TARGETS)

    if not dry_run and not force:
        blockers = _restore_runtime_blockers()
        if blockers:
            return {
                "ok": False,
                "status": "blocked",
                "dry_run": False,
                "targets": selected,
                "errors": blockers,
                "items": [],
                "reclaimed_bytes": 0,
            }

    with _COMPACT_LOCK:
        pre_backup = None
        if create_backup and not dry_run:
            pre_backup = create_backup_archive(settings, label="pre-compact")

        items: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        total_reclaimed = 0

        for name in selected:
            path = target_paths[name]
            before = inspect_sqlite_file(path, name=name)
            if not before.get("exists"):
                items.append(
                    {
                        "name": name,
                        "status": "skipped_missing",
                        "before_bytes": 0,
                        "after_bytes": 0,
                        "reclaimed_bytes": 0,
                    }
                )
                continue
            if dry_run:
                estimated = int(before.get("reclaimable_bytes") or 0)
                total_reclaimed += estimated
                items.append(
                    {
                        "name": name,
                        "status": "dry_run",
                        "before_bytes": int(before.get("total_disk_bytes") or 0),
                        "after_bytes": max(0, int(before.get("total_disk_bytes") or 0) - estimated),
                        "estimated_reclaimable_bytes": estimated,
                        "reclaimed_bytes": estimated,
                    }
                )
                continue

            try:
                conn = sqlite3.connect(str(path), timeout=15.0, isolation_level=None)
                try:
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    conn.execute("VACUUM;")
                    conn.execute("PRAGMA optimize;")
                finally:
                    conn.close()
                after = inspect_sqlite_file(path, name=name)
                before_total = int(before.get("total_disk_bytes") or 0)
                after_total = int(after.get("total_disk_bytes") or 0)
                reclaimed = max(0, before_total - after_total)
                total_reclaimed += reclaimed
                items.append(
                    {
                        "name": name,
                        "status": "compacted",
                        "before_bytes": before_total,
                        "after_bytes": after_total,
                        "reclaimed_bytes": reclaimed,
                        "after_freelist_count": int(after.get("freelist_count") or 0),
                    }
                )
            except Exception as exc:
                err_msg = str(exc)[:240] or "sqlite compaction failed"
                errors.append({"name": name, "error": err_msg})
                items.append(
                    {
                        "name": name,
                        "status": "failed",
                        "before_bytes": int(before.get("total_disk_bytes") or 0),
                        "after_bytes": int(before.get("total_disk_bytes") or 0),
                        "reclaimed_bytes": 0,
                        "error": err_msg,
                    }
                )

        payload: dict[str, Any] = {
            "ok": not errors,
            "status": "dry_run" if dry_run else ("compacted" if not errors else "partial_failure"),
            "dry_run": bool(dry_run),
            "targets": selected,
            "reclaimed_bytes": total_reclaimed,
            "items": items,
            "errors": errors,
        }
        if pre_backup is not None:
            payload["pre_compact_backup"] = pre_backup
        return payload
