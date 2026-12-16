from __future__ import annotations

import os
from pathlib import Path


_NON_PAPER_SOURCE_STEMS = {
    "quality_report",
    "assets_manifest",
    "output",
}

_NON_PAPER_SOURCE_NAMES = {
    "quality_report.md",
    "quality_report.en.md",
    "quality_report.pdf",
    "assets_manifest.md",
    "assets_manifest.pdf",
    "output.md",
    "output.pdf",
}

_NON_PAPER_SOURCE_DIRS = {
    ".conversion_cache",
}


def text_candidate(meta: object) -> bool:
    """A generated image locator can be opened by tag, never ranked as author prose."""
    if not isinstance(meta, dict):
        return True
    return meta.get("evidence_ready") is not False and "printed_equation_tag" not in meta


def is_nonpaper_artifact_source(source_path: str) -> bool:
    raw = str(source_path or "").strip()
    if not raw:
        return True
    p = Path(raw)
    low_name = p.name.strip().lower()
    low_stem = p.stem.strip().lower()
    low_parts = {str(part or "").strip().lower() for part in p.parts}
    if low_parts & _NON_PAPER_SOURCE_DIRS:
        return True
    if low_name in _NON_PAPER_SOURCE_NAMES:
        return True
    if low_stem.endswith(".en"):
        low_stem = low_stem[:-3]
    if low_stem in _NON_PAPER_SOURCE_STEMS:
        return True
    if "markdown quality analysis report" in low_name:
        return True
    if low_name.startswith("page_") and low_name.endswith("_original_tables.md"):
        return True
    return False


def is_excluded_source_path(source_path: str) -> bool:
    return is_nonpaper_artifact_source(source_path)


def _temporary_parts(path: Path) -> bool:
    return any(
        part in {"temp", "__pycache__"} or part.startswith(("__upload__", "_tmp_", "tmp_"))
        for part in (value.strip().lower() for value in path.parts)
    )


def is_temporary_source_path(source_path: str) -> bool:
    """Check artifacts within the configured source root, not its ancestors."""
    raw = str(source_path or "").strip().replace("\\", "/")
    if is_excluded_source_path(raw):
        return True
    path = Path(raw)
    if not _temporary_parts(path):
        return False

    # Packaged libraries keep Markdown and the index in sibling directories.
    # Their ancestor can legitimately be called Temp. A staging subdirectory
    # or upload in either library is still ineligible, including in a basket.
    try:
        source = path.expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return True
    for key in ("KB_MD_DIR", "KB_DB_DIR"):
        configured = os.environ.get(key, "").strip()
        if not configured:
            continue
        try:
            root = Path(configured).expanduser().resolve()
        except (OSError, RuntimeError, ValueError):
            continue
        if source.is_relative_to(root) and not _temporary_parts(source.relative_to(root)):
            return False
    return True
