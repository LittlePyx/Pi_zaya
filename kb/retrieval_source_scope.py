from __future__ import annotations

from array import array
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from heapq import merge
import os
from pathlib import Path
import stat


def source_path_key(value: object) -> str:
    return str(value or "").strip().replace("\\", "/").casefold()


@dataclass(frozen=True)
class RetrievalSourceScope:
    """Explicit local source paths; an empty selection never means all sources."""

    paths: frozenset[str]

    @classmethod
    def from_paths(cls, paths: Sequence[str] | None) -> RetrievalSourceScope:
        return cls(frozenset(key for path in paths or () if (key := source_path_key(path))))

    def contains(self, hit: dict) -> bool:
        meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
        return source_path_key(meta.get("source_path")) in self.paths


def explicit_source_path(value: str) -> bool:
    label = source_path_key(value)
    return "/" in label and not label.startswith("10.")


def _canonical_source(value: str) -> str:
    try:
        path = Path(value.replace("\\", "/")).expanduser()
        if os.name == "nt":
            # Existing paths need no second stat to disambiguate a possible
            # symlink loop. Keep non-strict behavior for missing components.
            try:
                return source_path_key(path.resolve(strict=True))
            except OSError:
                pass
        return source_path_key(path.resolve(strict=False))
    except (OSError, ValueError, RuntimeError):
        return source_path_key(value)


# Path.resolve() performs filesystem I/O on Windows, including junctions.
# Bound the total workers and submit at most one batch per worker per call.
# Only the pool is shared. Targets must be resolved again on every request.
_PATH_WORKERS = 6
_PATH_POOL = ThreadPoolExecutor(max_workers=_PATH_WORKERS, thread_name_prefix="kb-source")


def _resolve_batch(paths: list[str]) -> dict[str, str]:
    return {path: _canonical_source(path) for path in paths}


def _ordinary_siblings(paths: list[str]) -> dict[str, str]:
    """Resolve a shared parent once, only for exact, ordinary Windows filenames."""
    by_parent: dict[str, dict[str, str]] = {}
    for value in paths:
        path = Path(value)
        if (path.is_absolute() and len(path.drive) == 2 and path.name and ".." not in path.parts
                and not path.name.endswith((" ", ".")) and ":" not in path.name):
            by_parent.setdefault(str(path.parent), {})[path.name] = value

    targets = {}
    for parent, names in by_parent.items():
        if len(names) < 24:
            continue
        try:
            root = Path(parent).resolve(strict=True)
            with os.scandir(parent) as entries:
                for count, entry in enumerate(entries):
                    if not names or count > max(4096, len(paths) * 4):
                        break
                    raw = names.pop(entry.name, None)
                    if not raw:
                        continue
                    info = entry.stat(follow_symlinks=False)
                    if (stat.S_ISREG(info.st_mode)
                            and not info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                        targets[raw] = source_path_key(root / entry.name)
        except (OSError, RuntimeError, ValueError):
            # Missing, renamed and inaccessible files take the normal path.
            continue
    return targets


def _source_targets(paths: list[str]) -> dict[str, str]:
    if os.name != "nt" or len(paths) < 64:
        return _resolve_batch(paths)
    targets = _ordinary_siblings(paths)
    remaining = [path for path in paths if path not in targets]
    if len(remaining) < 64:
        targets.update(_resolve_batch(remaining))
        return targets
    batches = [remaining[i::_PATH_WORKERS] for i in range(_PATH_WORKERS)]
    for batch in _PATH_POOL.map(_resolve_batch, batches):
        targets.update(batch)
    return targets


def _matched_path(item: dict) -> str:
    status = str(item.get("libraryMatchStatus") or item.get("library_match_status") or "").strip().lower()
    match = item.get("libraryMatchPath") or item.get("library_match_path")
    return str(match).strip() if match and status in {"ready", "matched", "exact"} else ""


def basket_source(item: dict) -> str:
    return str(_matched_path(item) or item.get("sourcePath") or item.get("source_path")
               or item.get("sourceName") or item.get("source_name") or item.get("doi")
               or item.get("title") or "").strip()[:1200]


def selected_anchor_matches(hit: dict, item: dict) -> bool | None:
    """A known block mismatch must not be overridden by a shared heading.

    Ordinary prose chunks may predate anchor indexing. A literal excerpt
    can still identify the passage when no coordinate is available.
    """
    if _matched_path(item):
        return None  # The reference row belongs to the citing paper.
    block = str(item.get("blockId") or item.get("block_id") or "").strip()
    anchor = str(item.get("anchorId") or item.get("anchor_id") or item.get("anchor") or "").strip()
    meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
    blocks = {str(meta.get("block_id") or "").strip()} - {""}
    if isinstance(meta.get("block_ids"), (tuple, list)):
        blocks.update(str(key) for key in meta["block_ids"] if key)
    hit_anchor = str(meta.get("anchor_id") or meta.get("anchor") or "").strip()
    if block and blocks and block not in blocks:
        return False
    if anchor and hit_anchor:
        return anchor == hit_anchor
    if block and blocks:
        return True
    quote = item.get("excerpt") or item.get("shelfExcerpt") or item.get("evidence_quote") or ""
    if not block and not anchor and not (item.get("kind") == "reader_selection" and quote):
        return None
    excerpt = " ".join(str(quote).split()).casefold().rstrip("…")
    body = " ".join(str(hit.get("text") or "").split()).casefold()
    return len(excerpt) >= 8 and (excerpt in body or (len(body) >= 24 and body in excerpt))


def source_positions(chunks: list[dict]) -> dict[str, array]:
    """Index only the stored spellings and row numbers. Filesystem targets can change."""
    positions: dict[str, array] = {}
    for index, row in enumerate(chunks):
        meta = row.get("meta") if isinstance(row, dict) else None
        if isinstance(meta, dict) and (path := str(meta.get("source_path") or "").strip()):
            if path not in positions:
                positions[path] = array("I")
            positions[path].append(index)
    return positions


def scoped_source_groups(
    chunks: list[dict], requested: Sequence[str], selection: Sequence[dict] | None = None,
    *, positions: dict[str, array] | None = None,
) -> list[list[dict]]:
    """Resolve full paths exactly; a bare label may match just one distinct source."""
    if not requested:
        return []
    if positions is None:
        positions = source_positions(chunks)
    groups: dict[str, list[array]] = {}
    aliases: dict[str, set[str]] = {}
    canonical = _source_targets(list(positions))
    needs_aliases = any(not explicit_source_path(s) for s in requested) or any(
        not explicit_source_path(basket_source(item)) for item in selection or []
    )
    for path, indices in positions.items():
        key = canonical[path]
        groups.setdefault(key, []).append(indices)
        if needs_aliases:
            aliases.setdefault(source_path_key(key.rsplit("/", 1)[-1]), set()).add(key)
            for i in indices:
                meta = chunks[i]["meta"]
                for label in (meta.get("source_name"), meta.get("title"), meta.get("doi")):
                    if label:
                        aliases.setdefault(source_path_key(label), set()).add(key)

    def resolve(raw: str) -> str:
        if explicit_source_path(raw):
            return canonical[raw] if raw in canonical else _canonical_source(raw)
        matches = aliases.get(source_path_key(raw), set())
        return next(iter(matches)) if len(matches) == 1 else ""

    constraints: dict[str, list[dict]] = {}
    for item in selection or []:
        constraints.setdefault(resolve(basket_source(item)), []).append(item)
    selected = []
    for key in dict.fromkeys(resolve(raw) for raw in requested):
        indices_by_path = groups.get(key)
        if not indices_by_path:
            continue
        # Links and their targets can have interleaved rows in the original index.
        order = indices_by_path[0] if len(indices_by_path) == 1 else merge(*indices_by_path)
        rows = [chunks[i] for i in order]
        if selection:
            items = constraints.get(key, [])
            rows = [row for row in rows if any(selected_anchor_matches(row, item) is not False for item in items)]
        if rows:
            selected.append(rows)
    return selected
