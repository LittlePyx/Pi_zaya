"""Bind an offline image lookup to a live reader target without a text citation."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

from api import deps
from kb.equation_images import PrintedEquation, location_only
from kb.equation_tags import requested_equation_tags
from kb.library_paths import resolve_library_paths
from kb.numbered_evidence import requested_pages
from kb.path_safety import resolve_existing_file_under_roots
from kb.source_blocks import load_source_blocks_cached
from kb.source_filters import is_temporary_source_path


def _live_target(source: str, item: PrintedEquation) -> dict:
    from PIL import Image

    if not source or is_temporary_source_path(source) or Path(source).suffix.lower() != ".md":
        return {}
    root = resolve_library_paths(deps.get_settings(), deps.load_prefs()).md_dir
    path = resolve_existing_file_under_roots(source, [root])
    if not path or path.suffix.lower() != ".md":
        return {}
    picture = path.parent / "assets" / item.asset
    if (resolve_existing_file_under_roots(picture, [root]) != picture
            or not 0 < picture.stat().st_size <= 24 * 1024 * 1024):
        return {}
    matches = [b for b in load_source_blocks_cached(path) if b.get("kind") == "equation"
               and b.get("page_start") == b.get("page_end") == item.page
               and b.get("equation_tag") == item.tag]
    if len(matches) != 1:
        return {}
    block = matches[0]
    if (block.get("asset_name") != item.asset or block.get("conversion_fallback_kind") != "equation_image"
            or block.get("raw_text") != item.locator() or not block.get("block_id") or not block.get("anchor_id")):
        return {}
    # The cache key uses size and mtime. Check the physical markdown line
    # as well, even if an edited source kept the same size and timestamp.
    start = int(block["line_start"])
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if not (1 <= start <= len(lines)) or lines[start-1].strip() != item.markdown():
        return {}
    markers = [m[1] for line in lines[:start-1]
               if (m := re.fullmatch(r"<!--\s*kb_page:\s*([1-9]\d*)\s*-->", line.strip()))]
    if not markers or markers[-1] != str(item.page):
        return {}
    data = picture.read_bytes()
    try:
        with Image.open(BytesIO(data), formats=("PNG",)) as image:
            image.verify()
    except Image.DecompressionBombError:
        return {}
    return dict(image_sha256=sha256(data).hexdigest(), block_id=block["block_id"], anchor_id=block["anchor_id"],
                anchor_kind="equation", equation_tag=item.tag)


def bind_location(slot: dict, hit: dict) -> None:
    if not (item := location_only(hit)):
        return
    slot.update(claim_type="formula_location_claim", cite_policy="locate_only", evidence_quote="")
    try:
        slot.update(_live_target(slot["source_path"], item))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, SyntaxError):
        # Missing or corrupt assets disable this button, not the conversation.
        return


def reader_locations(prompt, body, hits, slots, expected, paths):
    from kb.agent.tools import _format_grounded_evidence_bullet

    tags = requested_equation_tags(prompt)
    pages = requested_pages(prompt)
    if not tags or not len(hits) == len(slots) == len(expected) == len(paths):
        return []
    counts = Counter(body.splitlines())
    actions = []
    for i, hit in enumerate(hits, 1):
        slot = expected[i-1]
        if (slots[i-1] != slot or paths[i-1] != slot["source_path"]
                or not slot.get("image_sha256") or slot.get("claim_type") != "formula_location_claim"
                or not (item := location_only(hit)) or item.tag.casefold() not in tags
                or (pages and pages != {str(item.page)}) or hit["meta"].get("ref_answer_citation_num") != i):
            continue
        for zh in (True, False):
            line = _format_grounded_evidence_bullet(i, hit, prefer_zh=zh)
            if counts[line] == 1:
                actions.append(dict(slot=i, page=item.page, tag=item.tag, line=line))
                break
    # Do not infer which one of two indistinguishable filenames the user saw.
    unique = Counter(a["line"] for a in actions)
    return [a for a in actions if unique[a["line"]] == 1] if len(actions) <= 4 else []
