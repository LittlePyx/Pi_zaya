from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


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


def _canonical_source(value: str) -> str:
    try:
        return source_path_key(Path(value.replace("\\", "/")).expanduser().resolve(strict=False))
    except (OSError, ValueError, RuntimeError):
        return source_path_key(value)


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


def scoped_source_groups(
    chunks: list[dict], requested: Sequence[str], selection: Sequence[dict] | None = None,
) -> list[list[dict]]:
    """Resolve full paths exactly; a bare label may match just one distinct source."""
    if not requested:
        return []
    groups: dict[str, list[dict]] = {}
    aliases: dict[str, set[str]] = {}
    canonical: dict[str, str] = {}
    for row in chunks:
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        path = str(meta.get("source_path") or "").strip()
        if not path:
            continue
        if path not in canonical:
            canonical[path] = _canonical_source(path)
        key = canonical[path]
        groups.setdefault(key, []).append(row)
        for label in (key.rsplit("/", 1)[-1], meta.get("source_name"), meta.get("title"), meta.get("doi")):
            if label:
                aliases.setdefault(source_path_key(label), set()).add(key)

    def resolve(raw: str) -> str:
        label = source_path_key(raw)
        if "/" in label and not label.startswith("10."):
            return _canonical_source(raw)
        matches = aliases.get(label, set())
        return next(iter(matches)) if len(matches) == 1 else ""

    constraints: dict[str, list[dict]] = {}
    for item in selection or []:
        constraints.setdefault(resolve(basket_source(item)), []).append(item)
    selected = []
    for key in dict.fromkeys(resolve(raw) for raw in requested):
        rows = groups.get(key, [])
        if selection:
            items = constraints.get(key, [])
            rows = [row for row in rows if any(selected_anchor_matches(row, item) is not False for item in items)]
        if rows:
            selected.append(rows)
    return selected
