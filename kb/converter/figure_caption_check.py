"""Cross-check distant captions against current Markdown and local reading anchors."""
from __future__ import annotations

from bisect import bisect_right
import json
from pathlib import Path
import re

from .shared_figure_captions import PAGE_MARKER, _body, _IMAGE


def verified_caption_lines(path: Path | None, lines: list[str]) -> set[int]:
    if not path:
        return set()
    try:
        root = Path(path).parent / "assets"
        figures, blocks = [json.loads((root / name).read_text(encoding="utf-8"))
                           for name in ("figure_index.json", "anchor_index.json")]
        if not all(d.get("doc_id") and d["doc_id"] == figures["doc_id"]
                   and Path(d["doc_path"]).resolve() == Path(path).resolve() for d in (figures, blocks)):
            return set()
        anchors = {a["block_id"]: a for a in blocks["anchors"]}
        if len(anchors) != len(blocks["anchors"]):
            return set()
        starts = []
        for i, line in enumerate(lines, 1):
            if marker := PAGE_MARKER.fullmatch(line.strip()):
                if marker[1] != str(len(starts) + 1):
                    return set()
                starts.append(i)
        result = set()
        for row in figures["figures"]:
            asset, number, page = row["asset_name"], row.get("paper_figure_number"), row["page"]
            image = anchors.get(row.get("figure_block_id"))
            caption = anchors.get(row.get("caption_block_id"))
            if (not image or not caption or type(number) is not int or not 1 <= number <= 9999
                    or not page or row.get("fig_no") != number
                    or image.get("asset_name") != asset or image.get("kind") != "figure"
                    or not image.get("figure_key") or image.get("paper_figure_number") != number
                    or caption.get("kind") != "paragraph"):
                continue
            # Detached captions can be plain paragraphs. The index only
            # links these through the figure row, never by nearby text.
            if not caption.get("figure_role"):
                if not (row.get("caption_bbox") or row.get("shared_caption_from")) or caption.get("figure_key"):
                    continue
            elif (caption["figure_role"] != "caption" or image["figure_key"] != caption.get("figure_key")
                  or caption.get("paper_figure_number") != number):
                continue
            if not all(a.get("page_start") == a.get("page_end") == page and
                       1 <= a["line_start"] <= a["line_end"] <= len(lines)
                       and bisect_right(starts, a["line_start"]) == bisect_right(starts, a["line_end"]) == page
                       for a in (image, caption)):
                continue
            pos = image["line_start"]
            link = _IMAGE.fullmatch(lines[pos - 1].strip())
            if (not link or link[2] != asset or not re.fullmatch(rf"fig(?:ure)?\.?(?:\s*{number})?", link[1], re.I)
                    or image["line_end"] != pos):
                continue
            actual = " ".join(lines[caption["line_start"] - 1:caption["line_end"]])
            body = _body(actual, number)
            # Only the preview in the anchor index is capped at 1,200.
            # Compare the complete current caption with the figure row.
            preview = _body(caption["text"], number)
            if (len(body) >= 20 and body == _body(row["caption"], number)
                    and (body == preview or (len(caption["text"]) == 1200 and preview and body.startswith(preview)))):
                result.add(pos)
        return result
    except (OSError, ValueError, AttributeError, IndexError, KeyError, TypeError, RuntimeError, OverflowError):
        return set()
