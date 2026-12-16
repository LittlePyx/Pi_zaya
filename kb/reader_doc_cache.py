from __future__ import annotations

import copy
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_CACHE: OrderedDict[str, tuple[tuple[Any, ...], dict[str, Any]]] = OrderedDict()
_MAX_ENTRIES = 24


def _stat_sig(path: Path | None) -> tuple[int, int]:
    if path is None:
        return (0, 0)
    try:
        st = path.stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


def get_or_build_cached_reader_doc(
    *,
    md_path: Path,
    library_db_path: Path | None,
    references_index_path: Path | None,
    asset_roots: list[Path] | tuple[Path, ...],
    builder: Callable[[], dict[str, Any]],
    doc_hash: str = "",
) -> tuple[dict[str, Any], bool]:
    """Cache parsed documents. Reader callers pass the hash of the exact text the builder uses."""
    resolved_md = md_path.expanduser().resolve(strict=False)
    key = str(resolved_md).casefold()
    signature = (
        _stat_sig(resolved_md), doc_hash,
        _stat_sig(library_db_path),
        _stat_sig(references_index_path),
        tuple(str(Path(r).resolve(strict=False)).casefold() for r in asset_roots),
    )

    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None and cached[0] == signature:
            _CACHE.move_to_end(key)
            return copy.deepcopy(cached[1]), True

    built = builder()

    with _LOCK:
        _CACHE[key] = (signature, copy.deepcopy(built))
        _CACHE.move_to_end(key)
        while len(_CACHE) > _MAX_ENTRIES:
            _CACHE.popitem(last=False)

    return built, False


def clear_reader_doc_cache() -> None:
    with _LOCK:
        _CACHE.clear()
