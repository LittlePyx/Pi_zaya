from __future__ import annotations

import json
import os
import stat
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PREFS_LOCK = threading.RLock()
_DEFAULT_PREFS_PATH = Path(__file__).resolve().parent.parent / "user_prefs.json"


def resolve_prefs_path(default_path: Path | None = None) -> Path:
    """Resolve the active user_prefs.json path, honoring KB_USER_PREFS_PATH."""
    configured = str(os.environ.get("KB_USER_PREFS_PATH") or "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(default_path) if default_path is not None else _DEFAULT_PREFS_PATH


def _is_posix_host() -> bool:
    return os.name != "nt"


def _restrict_prefs_file_mode(path: Path) -> None:
    if not _is_posix_host():
        return
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def load_prefs(path: Path | None = None) -> dict[str, Any]:
    """Thread-safe local persistence reader for UI settings; non-object JSON returns {}."""
    with PREFS_LOCK:
        try:
            p = Path(path) if path is not None else resolve_prefs_path()
            if not p.exists():
                return {}
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
        return dict(data) if isinstance(data, Mapping) else {}


def atomic_save_prefs(path: Path, prefs: Mapping[str, Any]) -> None:
    """Atomically replace prefs JSON on disk under PREFS_LOCK with owner-only permissions."""
    with PREFS_LOCK:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(dict(prefs), ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            _restrict_prefs_file_mode(tmp_path)
            os.replace(str(tmp_path), str(p))
            _restrict_prefs_file_mode(p)
        finally:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass


def save_prefs(path: Path, prefs: Mapping[str, Any]) -> None:
    """Best-effort atomic persistence for UI settings."""
    try:
        atomic_save_prefs(path, prefs)
    except Exception:
        return
