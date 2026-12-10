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


_EPHEMERAL_CACHE_MEMO: dict[str, tuple[int, int, int]] = {}


def _measure_chat_ephemeral_cache_bytes(conn: sqlite3.Connection, *, cache_sig: tuple[str, int, int] | None = None) -> int:
    if cache_sig is not None:
        key_path, mtime_ns, fsize = cache_sig
        cached = _EPHEMERAL_CACHE_MEMO.get(key_path)
        if cached is not None and cached[0] == mtime_ns and cached[1] == fsize:
            return cached[2]

    total = 0
    try:
        ref_count = int((conn.execute("SELECT COUNT(*) FROM message_refs").fetchone() or [0])[0] or 0)
        if ref_count <= 600:
            row_refs = conn.execute(
                "SELECT COALESCE(SUM(LENGTH(rendered_payload_json)), 0) FROM message_refs WHERE rendered_payload_json <> ''"
            ).fetchone()
            total += int((row_refs or [0])[0] or 0)
        else:
            avg_ref = float(
                (
                    conn.execute(
                        "SELECT COALESCE(AVG(LENGTH(rendered_payload_json)), 0) FROM (SELECT rendered_payload_json FROM message_refs ORDER BY rowid DESC LIMIT 400)"
                    ).fetchone()
                    or [0.0]
                )[0]
                or 0.0
            )
            total += int(round(avg_ref * ref_count))
    except sqlite3.Error:
        pass
    try:
        msg_count = int((conn.execute("SELECT COUNT(*) FROM messages").fetchone() or [0])[0] or 0)
        if msg_count <= 600:
            row_meta = conn.execute(
                """
                SELECT COALESCE(SUM(
                    CASE
                        WHEN INSTR(meta_json, '"render_cache"') > 0
                             AND json_valid(meta_json)
                             AND json_type(meta_json, '$.render_cache') IS NOT NULL
                        THEN COALESCE(LENGTH(json_extract(meta_json, '$.render_cache')), 0)
                        ELSE 0
                    END
                ), 0)
                FROM messages
                """
            ).fetchone()
            total += int((row_meta or [0])[0] or 0)
        else:
            avg_meta = float(
                (
                    conn.execute(
                        """
                        SELECT COALESCE(AVG(
                            CASE
                                WHEN INSTR(meta_json, '"render_cache"') > 0
                                     AND json_valid(meta_json)
                                     AND json_type(meta_json, '$.render_cache') IS NOT NULL
                                THEN COALESCE(LENGTH(json_extract(meta_json, '$.render_cache')), 0)
                                ELSE 0
                            END
                        ), 0)
                        FROM (SELECT meta_json FROM messages ORDER BY id DESC LIMIT 400)
                        """
                    ).fetchone()
                    or [0.0]
                )[0]
                or 0.0
            )
            total += int(round(avg_meta * msg_count))
    except sqlite3.Error:
        pass
    result = max(0, total)
    if cache_sig is not None:
        _EPHEMERAL_CACHE_MEMO[cache_sig[0]] = (cache_sig[1], cache_sig[2], result)
    return result


def prune_chat_sqlite_render_caches(conn: sqlite3.Connection) -> dict[str, int]:
    """
    Strip reconstructible UI render caches (`message_refs.rendered_payload_json` and
    `messages.meta_json$.render_cache`) while keeping all messages, raw retrieval hits,
    citation contracts, notes, matrices, and briefs 100% intact.
    """
    cleared_refs = 0
    pruned_metas = 0
    try:
        cur_refs = conn.execute(
            """
            UPDATE message_refs
            SET rendered_payload_json = '',
                rendered_payload_sig = '',
                render_status = '',
                render_error = '',
                render_error_detail = '',
                render_built_at = 0
            WHERE rendered_payload_json <> ''
            """
        )
        cleared_refs = max(0, int(cur_refs.rowcount or 0))
    except sqlite3.Error:
        pass
    try:
        cur_meta = conn.execute(
            """
            UPDATE messages
            SET meta_json = json_remove(meta_json, '$.render_cache')
            WHERE INSTR(meta_json, '"render_cache"') > 0
              AND json_valid(meta_json)
              AND json_type(meta_json, '$.render_cache') IS NOT NULL
            """
        )
        pruned_metas = max(0, int(cur_meta.rowcount or 0))
    except sqlite3.Error:
        pass
    return {
        "cleared_message_refs": cleared_refs,
        "pruned_message_metas": pruned_metas,
    }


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
            "ephemeral_cache_bytes": 0,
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
    ephemeral_cache_bytes = 0
    error = ""
    try:
        conn = sqlite3.connect(_readonly_sqlite_uri(p), uri=True, timeout=3.0)
        try:
            page_size = int((conn.execute("PRAGMA page_size").fetchone() or [0])[0] or 0)
            page_count = int((conn.execute("PRAGMA page_count").fetchone() or [0])[0] or 0)
            freelist_count = int((conn.execute("PRAGMA freelist_count").fetchone() or [0])[0] or 0)
            if name == "chat":
                try:
                    st = p.stat()
                    sig = (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size + wal_size))
                except OSError:
                    sig = None
                ephemeral_cache_bytes = _measure_chat_ephemeral_cache_bytes(conn, cache_sig=sig)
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
        "ephemeral_cache_bytes": ephemeral_cache_bytes,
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
    total_ephemeral_cache = sum(int(item.get("ephemeral_cache_bytes") or 0) for item in databases.values())
    return {
        "total_disk_bytes": total_disk,
        "total_reclaimable_bytes": total_reclaimable,
        "total_ephemeral_cache_bytes": total_ephemeral_cache,
        "databases": databases,
    }


def compact_sqlite_databases(
    settings: Settings,
    *,
    targets: list[str] | None = None,
    dry_run: bool = False,
    create_backup: bool = False,
    force: bool = False,
    prune_render_cache: bool = False,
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
                estimated = int(before.get("reclaimable_bytes") or 0) + (
                    int(before.get("ephemeral_cache_bytes") or 0) if prune_render_cache else 0
                )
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
                pruned_counts: dict[str, int] = {}
                conn = sqlite3.connect(str(path), timeout=30.0, isolation_level=None)
                try:
                    if prune_render_cache and name == "chat":
                        pruned_counts = prune_chat_sqlite_render_caches(conn)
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
                item_payload: dict[str, Any] = {
                    "name": name,
                    "status": "compacted",
                    "before_bytes": before_total,
                    "after_bytes": after_total,
                    "reclaimed_bytes": reclaimed,
                    "after_freelist_count": int(after.get("freelist_count") or 0),
                }
                if pruned_counts:
                    item_payload["pruned_render_cache"] = pruned_counts
                items.append(item_payload)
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
