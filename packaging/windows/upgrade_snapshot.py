"""Standalone metadata rollback points. Runs from the new installer's isolated runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import tempfile
import time
from collections.abc import Mapping
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


_KIND = "pi_zaya-pre-upgrade-v1"
_ROOT_FILES = {
    "chat.sqlite3": "KB_CHAT_DB",
    "library.sqlite3": "KB_LIBRARY_DB",
    "user_issues.sqlite3": "KB_USER_ISSUES_DB",
}
_INDEX_FILES = ("db/local_semantic_component_lifecycle.sqlite3", "db/local_semantic_preparation.sqlite3")
_ALLOWED = set(_ROOT_FILES).union(_INDEX_FILES)
_SIDECARS = ("-wal", "-shm", "-journal")
_TIMEOUT = 120.0


def _setting(env: Mapping[str, str], key: str, default: Path | None = None) -> Path:
    raw = env.get(key, "").strip()
    path = Path(raw).expanduser() if raw else default
    if path is None or not path.is_absolute():
        raise ValueError(f"{key} must be absolute during setup")
    return path


def _plain(path: Path, *, directory: bool = False) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    valid_type = stat.S_ISDIR if directory else stat.S_ISREG
    if not valid_type(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError("Unexpected filesystem object in upgrade paths")
    return True


def _paths(env: Mapping[str, str]) -> tuple[Path, dict[str, Path]]:
    if env.get("KB_APP_DATA_DIR", "").strip():
        root = _setting(env, "KB_APP_DATA_DIR")
    else:
        root = _setting(env, "LOCALAPPDATA") / "Pi_zaya"
    db = _setting(env, "KB_DB_DIR", root / "db")
    backup = _setting(env, "KB_BACKUP_DIR", root / "backups")
    _plain(root, directory=True)
    _plain(db, directory=True)
    sources = {name: _setting(env, key, root / name) for name, key in _ROOT_FILES.items()}
    sources.update({name: db / Path(name).name for name in _INDEX_FILES})
    selected = {}
    for name, source in sources.items():
        present = _plain(source)
        sidecars = [_plain(Path(str(source) + suffix)) for suffix in _SIDECARS]
        if present:
            if not source.stat().st_size:
                raise ValueError("An existing database is empty")
            selected[name] = source
        elif any(sidecars):
            raise ValueError("SQLite sidecar without a database")
    return backup, selected


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_database(source: Path, dest: Path) -> None:
    deadline = time.monotonic() + _TIMEOUT

    def progress(status: int, remaining: int, total: int) -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("Upgrade snapshot timed out")

    dest.parent.mkdir(exist_ok=True)
    # Keep SQLite's live WAL view on the source. Only sealed copies use immutable.
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=2)) as src:
        with closing(sqlite3.connect(dest, timeout=2)) as copy:
            src.backup(copy, pages=256, progress=progress, sleep=0.05)
            if copy.execute("PRAGMA journal_mode=DELETE").fetchone() != ("delete",):
                raise ValueError("Snapshot depends on a journal")


def _check(path: Path, expected: str) -> None:
    if not _plain(path) or not path.stat().st_size or _digest(path) != expected:
        raise ValueError("Upgrade snapshot checksum mismatch")
    if any(_plain(Path(str(path) + suffix)) for suffix in _SIDECARS):
        raise ValueError("Unexpected SQLite sidecar in snapshot")
    deadline = time.monotonic() + _TIMEOUT
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10000)
        db.execute("PRAGMA trusted_schema=OFF")
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("Invalid upgrade snapshot")


def verify_snapshot(folder: Path) -> dict[str, str]:
    folder = folder.absolute()
    manifest = folder / "manifest.json"
    if not _plain(folder, directory=True) or not _plain(manifest) or manifest.stat().st_size > 16384:
        raise ValueError("Missing or invalid snapshot manifest")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Invalid snapshot manifest")
    files = payload.get("sha256")
    if payload.get("kind") != _KIND or not isinstance(files, dict) or not files or not files.keys() <= _ALLOWED:
        raise ValueError("Unsupported upgrade snapshot")
    _plain(folder / "db", directory=True)
    if {name for name in _ALLOWED if _plain(folder / name)} != set(files):
        raise ValueError("Snapshot manifest and database set differ")
    for name, expected in files.items():
        _check(folder / name, expected)
    return files


def create_snapshot(env: Mapping[str, str], version: str) -> Path | None:
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.+-]+)?", version):
        raise ValueError("Invalid target version")
    backup, sources = _paths(env)
    if not sources:
        return None
    backup.mkdir(exist_ok=True, parents=True)
    _plain(backup, directory=True)
    created = datetime.now(timezone.utc)
    stage = Path(tempfile.mkdtemp(prefix=".pre-upgrade-", dir=backup))
    target = backup / f"pre-upgrade-{created:%Y%m%dT%H%M%S%f}Z-{stage.name[-8:]}"
    try:
        hashes = {}
        for name, source in sources.items():
            _copy_database(source, stage / name)
            hashes[name] = _digest(stage / name)
        payload = {"kind": _KIND, "created_utc": created.isoformat(), "upgrade_to": version, "sha256": hashes}
        with (stage / "manifest.json").open("x", encoding="utf-8") as output:
            json.dump(payload, output, indent=2)
            output.flush()
            os.fsync(output.fileno())
        verify_snapshot(stage)
        stage.rename(target)
        return target
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def recover_to(folder: Path, destination: Path) -> None:
    """Stage verified files in a new directory. Never replace a live database."""
    files = verify_snapshot(folder)
    destination = destination.absolute()
    if destination.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Choose a recovery folder outside the snapshot")
    if os.path.lexists(destination):
        raise FileExistsError("Recovery destination already exists")
    # Only publish the recovery directory after every file has been checked.
    # Cleanup is confined to a randomly named private staging directory.
    with tempfile.TemporaryDirectory(prefix=".restore-", dir=destination.parent) as tmp:
        recovered = Path(tmp) / "metadata"
        recovered.mkdir()
        for name, expected in files.items():
            dest = recovered / name
            dest.parent.mkdir(exist_ok=True)
            with (folder / name).open("rb") as src, dest.open("xb") as output:
                shutil.copyfileobj(src, output)
            _check(dest, expected)
        if os.path.lexists(destination):
            raise FileExistsError("Recovery destination already exists")
        recovered.rename(destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--before-upgrade", metavar="VERSION")
    action.add_argument("--verify", type=Path, metavar="SNAPSHOT")
    parser.add_argument("--recover-to", type=Path, metavar="NEW_FOLDER")
    args = parser.parse_args()
    if args.recover_to and not args.verify:
        parser.error("--recover-to requires --verify")
    try:
        if args.recover_to:
            recover_to(args.verify, args.recover_to)
            print("Verified SQLite metadata staged in a new directory.")
        elif args.verify:
            verify_snapshot(args.verify)
            print("Verified SQLite metadata snapshot.")
        else:
            created = create_snapshot(os.environ, args.before_upgrade)
            print("Verified SQLite metadata snapshot." if created else "No metadata to back up.")
        return 0
    except (ValueError, OSError, sqlite3.Error, AttributeError, TypeError) as exc:
        print(f"Upgrade snapshot failed ({type(exc).__name__}). Check paths, database health, locks and free space.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
