"""Read live Markdown only under the configured library for local excerpt checks."""
from __future__ import annotations

from pathlib import Path

from api import deps
from kb.library_paths import resolve_library_paths
from kb.path_safety import resolve_existing_file_under_roots
from kb.source_filters import is_temporary_source_path


def unique_excerpt(text: str, quote: str) -> bool:
    return bool(quote) and text.find(quote) == text.rfind(quote) >= 0


def live_markdown(source: str, max_bytes: int) -> tuple[Path, str] | None:
    if not source or Path(source).suffix.lower() != ".md" or is_temporary_source_path(source):
        return None
    root = resolve_library_paths(deps.get_settings(), deps.load_prefs()).md_dir
    path = resolve_existing_file_under_roots(source, [root])
    if (not path or path.suffix.lower() != ".md" or not 0 < path.stat().st_size <= max_bytes
            or (str(path) != source and is_temporary_source_path(str(path)))):
        return None
    return path, path.read_text(encoding="utf-8-sig")
